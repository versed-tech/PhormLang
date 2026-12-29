#include <prephorm/infer.h>

#include <inphorm/x64_regs.h>

#include <prephorm/fasm_driver.h>

#include <algorithm>   // std::max
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------
// FASM probe helper
// ----------------------------------------------------------------------------

// FASMX64.DLL provenance & upgrade path
// -----
// The bundled FASMX64.DLL is a THIRD-PARTY DLL wrapper around FASM's
// engine -- the official FASM distribution ships only the CLI assembler
// and IDE, not a DLL. Ours is currently FASM 1.73.1 (Jan 2019, as
// reported by fasm_GetVersion()). Any mnemonic added upstream since
// then will be rejected with FASMERR_ILLEGAL_INSTRUCTION here.
//
// Two DLL-wrapper projects with the fasm_Assemble + fasm_GetVersion
// entry points this driver expects :
//   - thechampagne/fasmdll  (https://github.com/thechampagne/fasmdll)
//     ships pre-built FASMX64.DLL + wrapper ASM source under SOURCE/DLL/
//   - danielkrupinski/FASM-DLL  (https://github.com/danielkrupinski/FASM-DLL)
//     wrapper ASM only, no binary
//
// To pick up a newer mnemonic : grab the current FASM Windows package
// from https://flatassembler.net/download.php, drop the DLL-wrapper ASM
// in beside it, and self-assemble to produce a new FASMX64.DLL. Then
// replace `x64/{Release,Debug,Release+ASan}/FASMX64.DLL`.
// The cell a per-size inference fills, with `error` cleared for it to report into.
static SubInfer new_sub(uint8_t size, std::string& error) {
    error.clear();
    SubInfer sub{};
    sub.size = size;
    return sub;
}

// A new zeroed row, selected by `predicate`, appended to `sub`'s variants.
static EncRow& add_row(SubInfer& sub, Predicate predicate) {
    sub.variants.emplace_back();
    EncRow& row = sub.variants.back();
    std::memset(&row, 0, sizeof(row));
    row.predicate = predicate;
    return row;
}

// A new ALWAYS row for a legacy-encoded GPR form: mandatory `prefix`, the `len` opcode bytes
// at `opcode`, and a REX rule of `rex_bits` plus W when the width needs it (`rex_w`).
static EncRow& gpr_row(SubInfer& sub, uint8_t prefix, const uint8_t* opcode, size_t len,
                       bool rex_w, uint8_t rex_bits) {
    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.prefix     = prefix;
    row.opcode_len = static_cast<uint8_t>(len);
    for (size_t i = 0; i < len; ++i) row.opcode[i] = opcode[i];
    row.rex_rule   = static_cast<uint8_t>((rex_w ? RexBit::W : 0) | rex_bits);
    return row;
}

// A size-1 cell holding one empty ALWAYS row: the slot of a width the family has no
// byte form for, kept so the cells stay indexed by size.
static SubInfer placeholder_cell() {
    SubInfer sub{};
    sub.size = 1;
    add_row(sub, Predicate::ALWAYS);
    return sub;
}

// A successful InferResult of the one cell `sub`.
static InferResult one_cell(SubInfer&& sub) {
    InferResult r;
    r.ok = true;
    r.subs.push_back(std::move(sub));
    return r;
}

static InferResult fail(const std::string& msg) {
    InferResult r;
    r.ok = false;
    r.error = msg;
    return r;
}

// The `width`-byte little-endian field at B[off], sign-extended: how an imm or a disp
// decodes. Width 1, 2, 4 or 8; 0 reads as 0 (no field).
static int64_t read_signed_le(const std::vector<uint8_t>& B, size_t off, unsigned width) {
    uint64_t v = 0;
    for (unsigned i = 0; i < width; ++i) v |= static_cast<uint64_t>(B[off + i]) << (i * 8);
    if (width == 0 || width >= 8) return static_cast<int64_t>(v);
    const int shift = 64 - static_cast<int>(width) * 8;
    return static_cast<int64_t>(v << shift) >> shift;
}

static std::string vformat(const char* fmt, va_list ap) {
    char buf[512];
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    return buf;
}

// `error` = the formatted message.
static void set_error(std::string& error, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    error = vformat(fmt, ap);
    va_end(ap);
}

// A failed InferResult carrying the formatted message.
static InferResult failf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    InferResult r = fail(vformat(fmt, ap));
    va_end(ap);
    return r;
}

// `error` = "`<mnemonic>` size=<size>: " + the formatted message: the form every per-size
// inference reports a mismatch in.
static void fail_at(std::string& error, const char* mnemonic, unsigned size, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const std::string msg = vformat(fmt, ap);
    va_end(ap);
    error = "`" + std::string(mnemonic) + "` size=" + std::to_string(size) + ": " + msg;
}

// ============================================================================
// infer_rr_at_size -- core inference for one (mnemonic, size) variant
// ============================================================================
//
// Single-size register-register inference. Probes FASM with 5
// register pair variants (baseline + rd_low + rd_hi + rs1_low +
// rs1_hi), diffs the byte sequences, and verifies each rule bit
// fires in EXACTLY the predicted position.
//
// `size`        : 1, 2, 4, or 8 -- selects the operand width.
// `rax`/`rcx`/`r9`: FASM register names for this size:
//                  size=1 -> "al"/"cl"/"r9b"
//                  size=2 -> "ax"/"cx"/"r9w"
//                  size=4 -> "eax"/"ecx"/"r9d"
//                  size=8 -> "rax"/"rcx"/"r9"
// `expected_prefix`: mandatory prefix byte (0x66 for size=2, 0 otherwise).
// `expect_rex_w`   : true iff baseline must have REX.W set
//                    (size=8 GPR ops, never size 1/2/4).

struct InferAtSizeConfig {
    const char* mnemonic;
    uint8_t     size;
    const char* rax;
    const char* rcx;
    const char* r9;
    uint8_t     expected_prefix;
    bool        expect_rex_w;
};

// One FASM probe of infer_rr_at_size: a register pair and the bytes FASM produced for it.
struct RrProbe {
    const char*          label   = nullptr;
    const char*          rd      = nullptr;
    const char*          rs1     = nullptr;
    int                  rd_idx  = 0;     // numeric reg index (low bits + 8*high_bit)
    int                  rs1_idx = 0;
    std::vector<uint8_t> bytes   = {};
};

// Assemble the 5 probes. false = FASM refused one (`error` set).
bool rr_assemble_probes(const InferAtSizeConfig& cfg, RrProbe (&probes)[5],
                        std::string& error) {
    // ---- 5 probes ---------------------------------------------------------
    // x64::RAX = 0, RCX = 1, R9 = 9 (independent of operand width).
    probes[0] = { "baseline", cfg.rax, cfg.rax, 0, 0, {} };
    probes[1] = { "rd_low",   cfg.rcx, cfg.rax, 1, 0, {} };   // rd low bit  0 -> 1
    probes[2] = { "rd_hi",    cfg.r9,  cfg.rax, 9, 0, {} };   // rd: REX.B + low bit
    probes[3] = { "rs1_low",  cfg.rax, cfg.rcx, 0, 1, {} };   // rs1 low bit 0 -> 1
    probes[4] = { "rs1_hi",   cfg.rax, cfg.r9,  0, 9, {} };   // rs1: REX.R + low bit

    for (auto& p : probes) {
        std::string snippet =
            std::string(cfg.mnemonic) + " " + p.rd + ", " + p.rs1;
        if (!fasm_assemble(snippet, p.bytes, error)) return false;
    }
    return true;
}

// The byte-level checks of infer_rr_at_size over its 5 probes, in order: the phases fill the
// layout members, each returns false with `error` set on a mismatch.
struct RrCheck {
    const InferAtSizeConfig&     cfg;
    std::string&                 error;
    const RrProbe               (&probes)[5];
    const std::vector<uint8_t>&  B0;
    const std::vector<uint8_t>&  Brd_lo;
    const std::vector<uint8_t>&  Brd_hi;
    const std::vector<uint8_t>&  Brs1_lo;
    const std::vector<uint8_t>&  Brs1_hi;
    size_t L            = 0;
    size_t rex_offset   = 0;
    bool   has_baseline_rex = false;
    size_t modrm_offset = 0;
    size_t opcode_start = 0;
    size_t opcode_len   = 0;

    bool check_lengths();
    bool locate_layout();
    bool check_opcode_and_rex();
    bool check_modrm();
};

bool RrCheck::check_lengths() {
    // Baseline + low-bit probes must match length. For sizes 1/2/4 where
    // baseline has no REX, rd_hi / rs1_hi gain exactly 1 byte (the REX
    // FASM had to add for r9). For size=8 baseline already has REX so all
    // 5 probes are the same length.
    L = probes[0].bytes.size();
    if (probes[1].bytes.size() != L) {  // rd_low
        fail_at(error, cfg.mnemonic, cfg.size,
            "rd_low probe length %zu != baseline %zu", probes[1].bytes.size(), L);
        return false;
    }
    if (probes[3].bytes.size() != L) {  // rs1_low
        fail_at(error, cfg.mnemonic, cfg.size,
            "rs1_low probe length %zu != baseline %zu", probes[3].bytes.size(), L);
        return false;
    }
    // rd_hi and rs1_hi are checked later (length depends on whether
    // baseline had a REX byte).
    if (L < 2 || L > 5) {
        set_error(error, "unexpected RR length %zu for `%s` size=%u (expected 2..5)",
            L, cfg.mnemonic, cfg.size);
        return false;
    }
    return true;
}

bool RrCheck::locate_layout() {
    // ---- Locate optional prefix + optional REX byte ----------------------
    //
    // Layout: [prefix?] [REX?] <opcode bytes> <ModR/M>
    //
    // Prefix is at byte 0 iff expected_prefix != 0. After prefix (or
    // at byte 0 if no prefix), REX may appear iff baseline has a
    // byte with high nibble 0x4. For size=8 GPR ops the REX is
    // mandatory (REX.W); for size 1/2/4 with rax/rcx operands the
    // baseline has no REX.
    size_t cur = 0;

    if (cfg.expected_prefix != 0) {
        if (B0[cur] != cfg.expected_prefix) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "byte 0 = 0x%02X, expected prefix 0x%02X", B0[cur], cfg.expected_prefix);
            return false;
        }
        // Prefix must be present in every probe at the same offset.
        for (auto& p : probes) {
            if (p.bytes[cur] != cfg.expected_prefix) {
                fail_at(error, cfg.mnemonic, cfg.size,
                    "probe '%s' missing expected prefix", p.label);
                return false;
            }
        }
        ++cur;
    }

    // REX byte detection in baseline.
    rex_offset = 0;
    has_baseline_rex = (B0[cur] & 0xF0) == 0x40;
    if (has_baseline_rex) {
        rex_offset = cur;
        ++cur;
    }

    if (cfg.expect_rex_w && !has_baseline_rex) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "expected REX.W in baseline but no REX byte found");
        return false;
    }
    if (cfg.expect_rex_w && (B0[rex_offset] & 0x48) != 0x48) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "baseline REX = 0x%02X, expected REX.W (0x48)", B0[rex_offset]);
        return false;
    }
    if (!cfg.expect_rex_w && has_baseline_rex) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "unexpected REX byte 0x%02X in baseline "
            "(size!=8 with rax/rcx should have no REX)", B0[rex_offset]);
        return false;
    }

    // ModR/M is the last byte. Opcode is between (REX or prefix end)
    // and ModR/M.
    modrm_offset = L - 1;
    opcode_start = cur;
    if (opcode_start > modrm_offset) {
        error = std::string("`") + cfg.mnemonic + "` size= ... unparseable layout";
        return false;
    }
    opcode_len = modrm_offset - opcode_start;
    if (opcode_len < 1 || opcode_len > 3) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "derived opcode_len = %zu, expected 1..3", opcode_len);
        return false;
    }
    return true;
}

bool RrCheck::check_opcode_and_rex() {
    // ---- Opcode bytes constant across low probes -------------------------
    // Only check rd_lo / rs1_lo : those preserve baseline's layout (same
    // length, same opcode position). The hi probes may have an inserted
    // REX byte shifting offsets -- their opcode constancy is implied by
    // the REX-bit and ModR/M checks below.
    for (size_t i = opcode_start; i < modrm_offset; ++i) {
        if (Brd_lo[i] != B0[i] || Brs1_lo[i] != B0[i]) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "opcode byte at offset %zu varies across low probes", i);
            return false;
        }
    }

    // ---- REX bit verification --------------------------------------------
    //
    // FASM 2-operand RMW form (opcodes 0x00/0x01/0x08/0x09/...): dst (Phorm
    // rd) goes in ModR/M r/m -> REX.B sources from rd. src (Phorm rs1)
    // goes in ModR/M reg -> REX.R sources from rs1.
    //
    // For sizes 1/2/4 with rax/rcx baselines, there's no baseline REX, so
    // the "delta" calculation against a virtual REX of 0x00 still works
    // (REX.B / REX.R appear from scratch in the rd_hi / rs1_hi probes,
    // which DO get a REX because of r9). For size=8, baseline REX is 0x48
    // and the delta is from that.

    // What the rd_hi / rs1_hi REX bytes should be relative to baseline:
    //
    //   size=8 baseline REX = 0x48 (W)
    //     rd_hi  : 0x49 = W | B
    //     rs1_hi : 0x4C = W | R
    //   sizes 1/2/4 baseline has no REX (effective value 0x00)
    //     rd_hi  : 0x41 = B   (no W, just B)
    //     rs1_hi : 0x44 = R
    uint8_t rex_baseline_value = has_baseline_rex ? B0[rex_offset] : 0x00;

    // ---- REX bit verification --------------------------------------------
    if (cfg.expect_rex_w) {
        // rd_hi (r9 in dst) -> REX.B (bit 0).
        if ((Brd_hi[rex_offset] ^ rex_baseline_value) != 0x01) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "rd_hi probe REX delta = 0x%02X, expected 0x01 (REX.B)",
                (Brd_hi[rex_offset] ^ rex_baseline_value));
            return false;
        }
        // rs1_hi (r9 in src) -> REX.R (bit 2).
        if ((Brs1_hi[rex_offset] ^ rex_baseline_value) != 0x04) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "rs1_hi probe REX delta = 0x%02X, expected 0x04 (REX.R)",
                (Brs1_hi[rex_offset] ^ rex_baseline_value));
            return false;
        }
        // Low-bit-only register changes should NOT touch REX.
        if (Brd_lo[rex_offset] != rex_baseline_value ||
            Brs1_lo[rex_offset] != rex_baseline_value) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "low-bit-only register change unexpectedly touched REX");
            return false;
        }
    } else {
        // sizes 1/2/4 with rax/rcx : baseline has no REX. rd_hi/rs1_hi
        // probes introduce a REX, growing byte length by 1.
        if (Brd_hi.size() != L + 1) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "rd_hi probe length %zu, expected %zu (REX added for r9)", Brd_hi.size(), L + 1);
            return false;
        }
        if (Brs1_hi.size() != L + 1) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "rs1_hi probe length %zu, expected %zu (REX added for r9)", Brs1_hi.size(), L + 1);
            return false;
        }
        // rd_hi probe's first byte after prefix (if any) should be REX with B set.
        size_t rex_pos_in_hi_probe = (cfg.expected_prefix != 0) ? 1 : 0;
        if (Brd_hi[rex_pos_in_hi_probe] != 0x41) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "rd_hi probe REX = 0x%02X, expected 0x41 (REX.B)", Brd_hi[rex_pos_in_hi_probe]);
            return false;
        }
        if (Brs1_hi[rex_pos_in_hi_probe] != 0x44) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "rs1_hi probe REX = 0x%02X, expected 0x44 (REX.R)", Brs1_hi[rex_pos_in_hi_probe]);
            return false;
        }
        // rd_lo / rs1_lo: same length as baseline, no REX (low regs).
        if (Brd_lo.size() != L || Brs1_lo.size() != L) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "low-bit probes changed length");
            return false;
        }
    }
    return true;
}

bool RrCheck::check_modrm() {
    // ---- ModR/M field verification ---------------------------------------
    // For low-bit probes (no REX, no length change), ModR/M is at the same
    // offset as baseline. For hi probes (sizes <8), ModR/M shifts by 1.
    uint8_t mr0    = B0[modrm_offset];
    uint8_t mr_rd  = Brd_lo[modrm_offset];
    uint8_t mr_rs1 = Brs1_lo[modrm_offset];

    if ((mr0 >> 6) != 0b11) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "ModR/M mod=%d, expected 11 (RegReg)", (mr0 >> 6));
        return false;
    }

    // rd (dst) -> r/m field (bits 2:0): rcx low bit changes byte by 0x01.
    if ((mr_rd ^ mr0) != 0x01) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "ModR/M rd_low delta = 0x%02X, expected 0x01 (r/m field)", (mr_rd ^ mr0));
        return false;
    }
    // rs1 (src) -> reg field (bits 5:3): rcx low bit changes byte by 0x08.
    if ((mr_rs1 ^ mr0) != 0x08) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "ModR/M rs1_low delta = 0x%02X, expected 0x08 (reg field)", (mr_rs1 ^ mr0));
        return false;
    }
    return true;
}

SubInfer infer_rr_at_size(const InferAtSizeConfig& cfg,
                          std::string& error) {
    SubInfer sub = new_sub(cfg.size, error);

    RrProbe probes[5];
    if (!rr_assemble_probes(cfg, probes, error)) return sub;

    RrCheck chk{ cfg, error, probes, probes[0].bytes, probes[1].bytes, probes[2].bytes,
                 probes[3].bytes, probes[4].bytes };
    if (!chk.check_lengths()) return sub;
    if (!chk.locate_layout()) return sub;
    if (!chk.check_opcode_and_rex()) return sub;
    if (!chk.check_modrm()) return sub;

    // ---- Populate EncRow -------------------------------------------------
    // REX rule. For size=8, REX.W is fixed. For sizes 1/2/4, no REX in the
    // baseline; the rule still needs B_rd / R_rs1 so the dispatcher emits
    // REX when an upper-bank register is used at runtime.
    EncRow& row = gpr_row(sub, cfg.expected_prefix, &chk.B0[chk.opcode_start], chk.opcode_len,
                          cfg.expect_rex_w, RexBit::B_rd | RexBit::R_rs1);

    // ModR/M: mod=11, reg/rm swapped (FASM r/m,reg form).
    row.has_modrm  = true;
    row.modrm_rule = ModRm::make_swapped(ModRm::Mod::RegReg);

    // Record probes for the self-check.
    sub.probes.reserve(5);
    for (const auto& p : probes) {
        sub.probes.push_back({ p.rd_idx, p.rs1_idx, 0, 0, p.bytes });
    }

    return sub;
}

// ============================================================================
// infer_digit_rd_at_size -- a /digit op on one register, at one operand width
// ============================================================================
//
// One shape, `[prefix?] [REX?] <opcode> <ModR/M> [imm]`, with ModR/M.reg the literal /digit
// that selects the operation and ModR/M.rm the register. Three kinds share it:
//   RI     `<mn> rd, imm`  Group 1 (0=ADD 1=OR 4=AND 5=SUB 6=XOR 7=CMP) and TEST
//   shift  `<mn> rd, cl`   SHL=/4 SHR=/5 SAR=/7 ROL=/0 ROR=/1 by CL (the count is the opcode's)
//   unary  `<mn> rd`       NEG/NOT/INC/DEC, and SETcc at size 1
//
// Three probes per size (no rs1 to vary):
//   baseline : rcx -- the general form (avoids the AL/AX/EAX/RAX short form FASM picks
//              for accumulator + imm).
//   rd_low   : rdx -- flips ModR/M.rm from 001 to 010.
//   rd_hi    : r9  -- introduces REX.B (sizes 1/2/4 also gain 1 byte for the added REX).
//
// An RI imm is chosen to force the FULL-width form per size (>127 to defeat FASM's imm8
// sign-extension shortcut for sizes >= 2); `imm_width` 0 means no imm.

struct InferDigitConfig {
    const char* mnemonic;
    uint8_t     size;
    const char* rcx_name;        // "cl"/"cx"/"ecx"/"rcx"
    const char* rdx_name;        // "dl"/"dx"/"edx"/"rdx"
    const char* r9_name;         // "r9b"/"r9w"/"r9d"/"r9"
    int64_t     imm_value;       // probe imm
    uint8_t     imm_width;       // expected imm byte count (1/2/4/4), 0 for none
    uint8_t     expected_prefix; // 0x66 for size=2, else 0
    bool        expect_rex_w;
    const char* operand;         // after the register: ", cl" for a shift; null for none
};

// The four GPR operand widths and the probe registers named at each.
struct GprWidth {
    uint8_t     size;
    const char* rcx_name;
    const char* rdx_name;
    const char* r9_name;
    uint8_t     prefix;
    bool        rex_w;
};
static const GprWidth kGprWidths[] = {
    { 1, "cl",  "dl",  "r9b", 0,    false },
    { 2, "cx",  "dx",  "r9w", 0x66, false },
    { 4, "ecx", "edx", "r9d", 0,    false },
    { 8, "rcx", "rdx", "r9",  0,    true  },
};

// `w`'s probe of `mnemonic` with `operand` after the register and an imm of `imm_width`.
static InferDigitConfig digit_config(const char* mnemonic, const GprWidth& w, int64_t imm,
                                     uint8_t imm_width, const char* operand) {
    return { mnemonic, w.size, w.rcx_name, w.rdx_name, w.r9_name, imm, imm_width,
             w.prefix, w.rex_w, operand };
}

static SubInfer infer_digit_rd_at_size(const InferDigitConfig& cfg,
                                       std::string& error) {
    SubInfer sub = new_sub(cfg.size, error);

    struct Probe {
        const char*          label;
        const char*          rd;
        int                  rd_idx;
        std::vector<uint8_t> bytes;
    };

    // x64 reg indices: rcx=1, rdx=2, r9=9.
    Probe probes[] = {
        { "baseline", cfg.rcx_name, 1, {} },
        { "rd_low",   cfg.rdx_name, 2, {} },
        { "rd_hi",    cfg.r9_name,  9, {} },
    };

    for (auto& p : probes) {
        std::string snippet = std::string(cfg.mnemonic) + " " + p.rd;
        if (cfg.operand) snippet += cfg.operand;
        if (cfg.imm_width > 0) snippet += ", " + std::to_string(cfg.imm_value);
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }

    const char* mn = cfg.mnemonic;
    const unsigned sz = cfg.size;

    // ---- Locate prefix / REX / opcode / ModR/M / imm in baseline ---------
    size_t cur = 0;
    const std::vector<uint8_t>& B0 = probes[0].bytes;

    if (cfg.expected_prefix != 0) {
        if (B0[cur] != cfg.expected_prefix) {
            fail_at(error, mn, sz, "byte 0 = 0x%02X, expected prefix 0x%02X",
                    B0[cur], cfg.expected_prefix);
            return sub;
        }
        ++cur;
    }

    bool has_baseline_rex = (B0[cur] & 0xF0) == 0x40;
    size_t rex_offset_b   = cur;
    if (has_baseline_rex) ++cur;

    if (cfg.expect_rex_w && !has_baseline_rex) {
        fail_at(error, mn, sz, "expected REX.W in baseline but no REX found");
        return sub;
    }

    // Expected layout: <opcode> <ModR/M> [imm]. Imm is at the end and
    // exactly cfg.imm_width bytes wide; ModR/M is just before; opcode
    // is between `cur` and ModR/M.
    if (B0.size() < cur + 1 + cfg.imm_width) {
        fail_at(error, mn, sz, "baseline length %zu too small for opcode+ModR/M+imm%u",
                B0.size(), cfg.imm_width);
        return sub;
    }
    size_t imm_offset    = B0.size() - cfg.imm_width;
    size_t modrm_offset  = imm_offset - 1;
    size_t opcode_start  = cur;
    size_t opcode_len    = modrm_offset - opcode_start;
    if (opcode_len < 1 || opcode_len > 3) {
        fail_at(error, mn, sz, "derived opcode_len = %zu, expected 1..3", opcode_len);
        return sub;
    }

    // ---- Verify imm bytes match the probed value -------------------------
    if (cfg.imm_width > 0) {
        const int64_t recovered = read_signed_le(B0, imm_offset, cfg.imm_width);
        if (recovered != cfg.imm_value) {
            fail_at(error, mn, sz, "imm bytes decode to %lld, expected %lld "
                    "(FASM may have chosen the imm8 shortcut form)",
                    static_cast<long long>(recovered), static_cast<long long>(cfg.imm_value));
            return sub;
        }
    }

    // ---- Verify opcode constancy across low probes -----------------------
    const std::vector<uint8_t>& Brd_lo = probes[1].bytes;
    if (Brd_lo.size() != B0.size()) {
        fail_at(error, mn, sz, "rd_low length %zu != baseline %zu", Brd_lo.size(), B0.size());
        return sub;
    }
    for (size_t i = opcode_start; i < modrm_offset; ++i) {
        if (Brd_lo[i] != B0[i]) {
            fail_at(error, mn, sz, "opcode byte at offset %zu varies between baseline and rd_low", i);
            return sub;
        }
    }

    // ---- ModR/M field checks ---------------------------------------------
    uint8_t mr_b  = B0[modrm_offset];
    uint8_t mr_lo = Brd_lo[modrm_offset];

    if (((mr_b >> 6) & 0x03) != 0b11) {
        fail_at(error, mn, sz, "ModR/M mod=%d (expected 11 / RegReg)", (mr_b >> 6) & 0x03);
        return sub;
    }

    uint8_t digit_b  = (mr_b  >> 3) & 0x07;
    uint8_t digit_lo = (mr_lo >> 3) & 0x07;
    if (digit_b != digit_lo) {
        fail_at(error, mn, sz, "/digit (ModR/M reg field) varies (baseline=%u, rd_low=%u)",
                digit_b, digit_lo);
        return sub;
    }

    uint8_t rm_b  = mr_b  & 0x07;
    uint8_t rm_lo = mr_lo & 0x07;
    if (rm_b != 1) {          // rcx low3 = 001
        fail_at(error, mn, sz, "baseline ModR/M.rm = %u (expected 1 / rcx)", rm_b);
        return sub;
    }
    if (rm_lo != 2) {         // rdx low3 = 010
        fail_at(error, mn, sz, "rd_low ModR/M.rm = %u (expected 2 / rdx)", rm_lo);
        return sub;
    }

    // ---- REX behavior on rd_hi (r9) --------------------------------------
    const std::vector<uint8_t>& Brd_hi = probes[2].bytes;
    if (has_baseline_rex) {
        // size=8: baseline has REX.W, rd_hi has REX.W | REX.B (same length).
        if (Brd_hi.size() != B0.size()) {
            fail_at(error, mn, sz, "rd_hi length %zu != baseline %zu", Brd_hi.size(), B0.size());
            return sub;
        }
        if ((Brd_hi[rex_offset_b] ^ B0[rex_offset_b]) != 0x01) {
            fail_at(error, mn, sz, "rd_hi REX delta = 0x%02X, expected 0x01 (REX.B)",
                    Brd_hi[rex_offset_b] ^ B0[rex_offset_b]);
            return sub;
        }
    } else {
        // sizes 1/2/4: baseline has no REX, rd_hi gains 1 byte (REX.B alone).
        if (Brd_hi.size() != B0.size() + 1) {
            fail_at(error, mn, sz, "rd_hi length %zu != baseline+1 %zu",
                    Brd_hi.size(), B0.size() + 1);
            return sub;
        }
        size_t rex_pos = (cfg.expected_prefix != 0) ? 1 : 0;
        if (Brd_hi[rex_pos] != 0x41) {
            fail_at(error, mn, sz, "rd_hi REX = 0x%02X, expected 0x41 (REX.B)", Brd_hi[rex_pos]);
            return sub;
        }
    }

    // ---- Populate EncRow -------------------------------------------------
    // REX rule: W (when size=8) plus B from rd (rd is in the r/m position).
    // No R bit -- the reg field is the literal /digit, not an operand.
    EncRow& row = gpr_row(sub, cfg.expected_prefix, &B0[opcode_start], opcode_len,
                          cfg.expect_rex_w, RexBit::B_rd);

    // ModR/M: mod=11, reg = /digit (literal extension), rm = rd.
    // kRegFromRs1 set so rm field sources from rd (with reg overridden
    // by extension digit, reg_src/swap doesn't matter for reg; rm still
    // needs to come from rd, so swap=1).
    row.has_modrm  = true;
    row.modrm_rule = ModRm::make_with_ext(ModRm::Mod::RegReg, digit_b) |
                     ModRm::kRegFromRs1;

    row.imm_size = cfg.imm_width;

    // Probes for the self-check. There is no rs1; for RI the imm field
    // carries the value to plug into Instruction::imm.
    const int64_t probe_imm = cfg.imm_width > 0 ? cfg.imm_value : 0;
    sub.probes.reserve(3);
    for (const auto& p : probes) {
        sub.probes.push_back({ p.rd_idx, 0, probe_imm, 0, p.bytes });
    }

    return sub;
}

// The accumulator form of a group-1 RI op: `<mn> al/ax/eax/rax, imm` has a one-byte
// opcode of its own (04/05 add, 2C/2D sub, 3C/3D cmp, ...) and no ModR/M -- one byte
// shorter than 80/81 /digit. `acc` names the accumulator at cfg.size.
static SubInfer infer_ri_accumulator(const InferDigitConfig& cfg, const char* acc,
                                     std::string& error) {
    SubInfer sub = new_sub(cfg.size, error);

    std::vector<uint8_t> B;
    char snippet[128];
    std::snprintf(snippet, sizeof(snippet), "%s %s, %lld", cfg.mnemonic, acc,
                  static_cast<long long>(cfg.imm_value));
    if (!fasm_assemble(snippet, B, error)) return sub;

    char buf[sizeof(snippet) + 128];   // a message quotes the whole snippet
    size_t cur = 0;
    if (cfg.expected_prefix != 0) {
        if (B.empty() || B[cur] != cfg.expected_prefix) {
            std::snprintf(buf, sizeof(buf), "`%s`: expected prefix 0x%02X", snippet,
                          cfg.expected_prefix);
            error = buf;
            return sub;
        }
        ++cur;
    }
    if (cfg.expect_rex_w) {
        if (B.size() <= cur || B[cur] != 0x48) {
            std::snprintf(buf, sizeof(buf), "`%s`: expected REX.W (0x48)", snippet);
            error = buf;
            return sub;
        }
        ++cur;
    }
    // opcode + imm, nothing else: FASM chose the accumulator form.
    if (B.size() != cur + 1 + cfg.imm_width) {
        std::snprintf(buf, sizeof(buf),
                      "`%s`: %zu bytes, expected %zu (the accumulator form: opcode + imm%u)",
                      snippet, B.size(), cur + 1 + cfg.imm_width, cfg.imm_width);
        error = buf;
        return sub;
    }
    const int64_t recovered = read_signed_le(B, cur + 1, cfg.imm_width);
    if (recovered != cfg.imm_value) {
        std::snprintf(buf, sizeof(buf), "`%s`: imm decodes to %lld", snippet,
                      static_cast<long long>(recovered));
        error = buf;
        return sub;
    }

    EncRow& row = add_row(sub, Predicate::RD_IS_ACC);
    row.prefix     = cfg.expected_prefix;
    row.opcode[0]  = B[cur];
    row.opcode_len = 1;
    row.rex_rule   = cfg.expect_rex_w ? RexBit::W : 0;
    row.has_modrm  = false;
    row.imm_size   = cfg.imm_width;

    sub.probes.push_back({ 0 /*rax*/, 0, cfg.imm_value, 0, B });
    return sub;
}

// ----------------------------------------------------------------------------
// Public API
// ----------------------------------------------------------------------------

InferResult infer_rr_single(const char* mnemonic) {
    InferAtSizeConfig cfg{
        mnemonic, /*size=*/8,
        /*rax=*/"rax", /*rcx=*/"rcx", /*r9=*/"r9",
        /*expected_prefix=*/0, /*expect_rex_w=*/true,
    };
    std::string err;
    SubInfer sub = infer_rr_at_size(cfg, err);
    if (!err.empty()) return fail(err);

    return one_cell(std::move(sub));
}

InferResult infer_rr_by_size(const char* mnemonic) {
    // Per-width FASM register names. The numeric reg indices stay the
    // same (rax=0, rcx=1, r9=9) -- only the assembly mnemonics change.
    const InferAtSizeConfig cfgs[] = {
        { mnemonic, /*size=*/1, "al",  "cl",  "r9b", /*prefix=*/0,    /*W=*/false },
        { mnemonic, /*size=*/2, "ax",  "cx",  "r9w", /*prefix=*/0x66, /*W=*/false },
        { mnemonic, /*size=*/4, "eax", "ecx", "r9d", /*prefix=*/0,    /*W=*/false },
        { mnemonic, /*size=*/8, "rax", "rcx", "r9",  /*prefix=*/0,    /*W=*/true  },
    };

    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (const auto& cfg : cfgs) {
        std::string err;
        SubInfer sub = infer_rr_at_size(cfg, err);
        if (!err.empty()) {
            return fail(err);
        }
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// ============================================================================
// Mixed-class RR inference (SSE / MOVD / MOVQ / CVT)
// ============================================================================
//
// Generic algorithm. All target ops share layout:
//   [prefix?] [REX?] 0x0F <opcode2> <ModR/M>
// with ModR/M.reg=rd's low3, ModR/M.rm=rs1's low3. REX.R sources from
// rd's high bit, REX.B from rs1's high bit, REX.W when expect_rex_w.

InferResult infer_mixed_rr(const InferMixedRRConfig& cfg) {
    SubInfer sub{};

    struct Probe {
        const char*          label;
        const char*          rd;
        const char*          rs1;
        int                  rd_idx;
        int                  rs1_idx;
        std::vector<uint8_t> bytes;
    };

    Probe probes[] = {
        { "baseline", cfg.rd_baseline, cfg.rs1_baseline,
          cfg.rd_baseline_idx, cfg.rs1_baseline_idx, {} },
        { "rd_low",   cfg.rd_low,      cfg.rs1_baseline,
          cfg.rd_low_idx,      cfg.rs1_baseline_idx, {} },
        { "rd_hi",    cfg.rd_hi,       cfg.rs1_baseline,
          cfg.rd_hi_idx,       cfg.rs1_baseline_idx, {} },
        { "rs1_low",  cfg.rd_baseline, cfg.rs1_low,
          cfg.rd_baseline_idx, cfg.rs1_low_idx,      {} },
        { "rs1_hi",   cfg.rd_baseline, cfg.rs1_hi,
          cfg.rd_baseline_idx, cfg.rs1_hi_idx,       {} },
    };

    std::string err;
    for (auto& p : probes) {
        std::string snippet =
            std::string(cfg.mnemonic) + " " + p.rd + ", " + p.rs1;
        if (!fasm_assemble(snippet, p.bytes, err)) return fail(err);
    }

    const std::vector<uint8_t>& B0 = probes[0].bytes;

    // ---- Locate prefix / REX / opcode / ModR/M in baseline ----
    size_t cur = 0;
    if (cfg.prefix != 0) {
        if (B0[cur] != cfg.prefix) {
            return failf("`%s` (mixed RR): byte 0 = 0x%02X, expected prefix 0x%02X",
                cfg.mnemonic, B0[cur], cfg.prefix);
        }
        ++cur;
    }

    bool   has_baseline_rex = (B0[cur] & 0xF0) == 0x40;
    size_t rex_offset_b     = cur;
    if (has_baseline_rex) ++cur;

    if (cfg.expect_rex_w && !has_baseline_rex) {
        return fail(std::string("`") + cfg.mnemonic +
                    "`: expected REX.W but no REX byte in baseline");
    }
    if (cfg.expect_rex_w && (B0[rex_offset_b] & 0x48) != 0x48) {
        return failf("`%s`: baseline REX = 0x%02X, expected 0x48 (REX.W)",
            cfg.mnemonic, B0[rex_offset_b]);
    }

    // Opcode is 1 to 3 bytes ending at ModR/M. Most mixed-RR ops use a
    // 2-byte opcode `0x0F XX`; the MOVX sub-row at (src=4, unsigned)
    // uses plain `mov r32, r32` -- a 1-byte opcode 0x89 with no 0F
    // escape. We don't require 0x0F; the opcode_len falls out of the
    // ModR/M position.
    size_t opcode_start = cur;
    size_t modrm_offset = B0.size() - 1;
    size_t opcode_len   = modrm_offset - opcode_start;
    if (opcode_len < 1 || opcode_len > 3) {
        return failf("`%s` (mixed RR): derived opcode_len = %zu, expected 1..3",
            cfg.mnemonic, opcode_len);
    }

    const std::vector<uint8_t>& Brd_lo  = probes[1].bytes;
    const std::vector<uint8_t>& Brd_hi  = probes[2].bytes;
    const std::vector<uint8_t>& Brs1_lo = probes[3].bytes;
    const std::vector<uint8_t>& Brs1_hi = probes[4].bytes;

    // Low probes preserve baseline's length.
    if (Brd_lo.size() != B0.size() || Brs1_lo.size() != B0.size()) {
        return failf("`%s`: low probe length mismatch (rd_lo=%zu, rs1_lo=%zu, baseline=%zu)",
            cfg.mnemonic, Brd_lo.size(), Brs1_lo.size(), B0.size());
    }

    // Opcode constant across low probes.
    for (size_t i = opcode_start; i < modrm_offset; ++i) {
        if (Brd_lo[i] != B0[i] || Brs1_lo[i] != B0[i]) {
            return failf("`%s`: opcode byte at offset %zu varies across low probes",
                cfg.mnemonic, i);
        }
    }

    // ModR/M: mod=11, reg field tracks rd's low3, rm field tracks rs1's
    // low3. rd_low changes the reg field; rs1_low changes the rm field.
    uint8_t mr0 = B0[modrm_offset];
    if ((mr0 >> 6) != 0b11) {
        return failf("`%s`: ModR/M mod=%d, expected 11 (RegReg)",
            cfg.mnemonic, (mr0 >> 6));
    }

    uint8_t mr_rd_lo  = Brd_lo[modrm_offset];
    uint8_t mr_rs1_lo = Brs1_lo[modrm_offset];

    // Which operand drives reg vs rm field depends on swap_operands.
    // swap=false: rd -> reg, rs1 -> rm.
    // swap=true:  rs1 -> reg, rd -> rm.
    uint8_t rd_low3_delta  = static_cast<uint8_t>(
        (cfg.rd_low_idx & 7) ^ (cfg.rd_baseline_idx & 7));
    uint8_t rs1_low3_delta = static_cast<uint8_t>(
        (cfg.rs1_low_idx & 7) ^ (cfg.rs1_baseline_idx & 7));
    uint8_t exp_rd_modrm_delta  = cfg.swap_operands
        ? rd_low3_delta                          // rd -> rm (low bits)
        : static_cast<uint8_t>(rd_low3_delta << 3);   // rd -> reg
    uint8_t exp_rs1_modrm_delta = cfg.swap_operands
        ? static_cast<uint8_t>(rs1_low3_delta << 3)   // rs1 -> reg
        : rs1_low3_delta;                        // rs1 -> rm

    if ((mr_rd_lo ^ mr0) != exp_rd_modrm_delta) {
        return failf("`%s`: ModR/M rd_low delta = 0x%02X, expected 0x%02X (%s field)",
            cfg.mnemonic, (mr_rd_lo ^ mr0), exp_rd_modrm_delta,
            cfg.swap_operands ? "rm" : "reg");
    }
    if ((mr_rs1_lo ^ mr0) != exp_rs1_modrm_delta) {
        return failf("`%s`: ModR/M rs1_low delta = 0x%02X, expected 0x%02X (%s field)",
            cfg.mnemonic, (mr_rs1_lo ^ mr0), exp_rs1_modrm_delta,
            cfg.swap_operands ? "reg" : "rm");
    }

    // REX behavior on hi probes.
    auto check_rex_hi = [&](const std::vector<uint8_t>& probe,
                             const char* who, uint8_t expected_delta_or_value) {
        if (has_baseline_rex) {
            if (probe.size() != B0.size()) {
                char buf[200];
                std::snprintf(buf, sizeof(buf),
                    "`%s`: %s length %zu != baseline %zu",
                    cfg.mnemonic, who, probe.size(), B0.size());
                return std::string(buf);
            }
            if ((probe[rex_offset_b] ^ B0[rex_offset_b]) != expected_delta_or_value) {
                char buf[200];
                std::snprintf(buf, sizeof(buf),
                    "`%s`: %s REX delta = 0x%02X, expected 0x%02X",
                    cfg.mnemonic, who,
                    probe[rex_offset_b] ^ B0[rex_offset_b],
                    expected_delta_or_value);
                return std::string(buf);
            }
        } else {
            if (probe.size() != B0.size() + 1) {
                char buf[200];
                std::snprintf(buf, sizeof(buf),
                    "`%s`: %s length %zu != baseline+1 %zu",
                    cfg.mnemonic, who, probe.size(), B0.size() + 1);
                return std::string(buf);
            }
            size_t rex_pos = (cfg.prefix != 0) ? 1 : 0;
            uint8_t expected_rex_byte = 0x40 | expected_delta_or_value;
            if (probe[rex_pos] != expected_rex_byte) {
                char buf[200];
                std::snprintf(buf, sizeof(buf),
                    "`%s`: %s REX = 0x%02X, expected 0x%02X",
                    cfg.mnemonic, who, probe[rex_pos], expected_rex_byte);
                return std::string(buf);
            }
        }
        return std::string();
    };

    // swap=false: rd -> reg field -> REX.R; rs1 -> rm field -> REX.B.
    // swap=true : rd -> rm field  -> REX.B; rs1 -> reg field -> REX.R.
    uint8_t rd_rex_bit  = cfg.swap_operands ? 0x01 : 0x04;
    uint8_t rs1_rex_bit = cfg.swap_operands ? 0x04 : 0x01;
    if (cfg.rd_hi_idx & 8) {
        std::string e = check_rex_hi(Brd_hi, "rd_hi", rd_rex_bit);
        if (!e.empty()) return fail(e);
    }
    if (cfg.rs1_hi_idx & 8) {
        std::string e = check_rex_hi(Brs1_hi, "rs1_hi", rs1_rex_bit);
        if (!e.empty()) return fail(e);
    }

    // ---- Populate EncRow -------------------------------------------------
    // REX rule:
    //   swap=false : R from rd (in reg), B from rs1 (in r/m).
    //   swap=true  : R from rs1 (in reg), B from rd (in r/m).
    EncRow& row = gpr_row(sub, cfg.prefix, &B0[opcode_start], opcode_len, cfg.expect_rex_w,
                          cfg.swap_operands ? (RexBit::R_rs1 | RexBit::B_rd)
                                            : (RexBit::R_rd | RexBit::B_rs1));

    // ModR/M: mod=11; swap_operands flips reg/rm sourcing via
    // kRegFromRs1. The dispatcher's build_modrm honors the swap.
    row.has_modrm  = true;
    uint8_t modrm_rule = ModRm::make(ModRm::Mod::RegReg);
    if (cfg.swap_operands) modrm_rule |= ModRm::kRegFromRs1;
    row.modrm_rule = modrm_rule;

    // Record probes for self-check.
    sub.probes.reserve(5);
    for (const auto& p : probes) {
        sub.probes.push_back({ p.rd_idx, p.rs1_idx, 0, 0, p.bytes });
    }

    return one_cell(std::move(sub));
}

// One operand's three probe registers -- the baseline, one differing in a low encoding
// bit, one in the high bank -- with their register indices.
struct MixedRRRegs {
    const char* baseline;
    const char* low;
    const char* hi;
    int         baseline_idx;
    int         low_idx;
    int         hi_idx;
};
static const MixedRRRegs kXmmRd   = { "xmm1", "xmm2", "xmm9", 1, 2, 9 };
static const MixedRRRegs kXmmRs   = { "xmm0", "xmm1", "xmm9", 0, 1, 9 };
static const MixedRRRegs kGpr64   = { "rax",  "rcx",  "r9",   0, 1, 9 };
static const MixedRRRegs kGpr32   = { "eax",  "ecx",  "r9d",  0, 1, 9 };
static const MixedRRRegs kGpr64Rs = { "rdx",  "rax",  "r9",   2, 0, 9 };

static InferMixedRRConfig mixed_rr_config(const char* mnemonic, uint8_t prefix, bool rex_w,
                                          const MixedRRRegs& rd, const MixedRRRegs& rs1,
                                          bool swap_operands) {
    InferMixedRRConfig cfg{};
    cfg.mnemonic = mnemonic;
    cfg.prefix = prefix;
    cfg.expect_rex_w = rex_w;
    cfg.rd_baseline = rd.baseline; cfg.rd_low = rd.low; cfg.rd_hi = rd.hi;
    cfg.rs1_baseline = rs1.baseline; cfg.rs1_low = rs1.low; cfg.rs1_hi = rs1.hi;
    cfg.rd_baseline_idx = rd.baseline_idx; cfg.rd_low_idx = rd.low_idx; cfg.rd_hi_idx = rd.hi_idx;
    cfg.rs1_baseline_idx = rs1.baseline_idx; cfg.rs1_low_idx = rs1.low_idx;
    cfg.rs1_hi_idx = rs1.hi_idx;
    cfg.swap_operands = swap_operands;
    return cfg;
}

// The scalar-FP mandatory prefix the precision letter `c` of a mnemonic selects: 'd'
// (double) is F2, 's' (single) is F3.
static uint8_t sd_ss_prefix(char c) {
    return (c == 'd' || c == 'D') ? 0xF2 : 0xF3;
}

InferResult infer_sse_sd_rr(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0xF2, false, kXmmRd, kXmmRs, false));
}

InferResult infer_sse_ss_rr(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0xF3, false, kXmmRd, kXmmRs, false));
}

// BMI1 single-source 64-bit GPR ops with F3 prefix : TZCNT, LZCNT,
// POPCNT. Encoding shape : `F3 REX.W 0F XX ModR/M(reg=rd, rm=rs1)`.
// Same structure as SSE_SS_RR (F3 + 0F + ModR/M) except :
//   - operands are 64-bit GPRs (rax/rcx/r9), not XMMs
//   - REX.W is set (64-bit operand size)
// The infer_mixed_rr engine probes baseline / low / hi register
// combinations and recovers the opcode + ModR/M rule from the FASM
// output bytes.
InferResult infer_bmi_rr_f3_64(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0xF3, true, kGpr64, kGpr64Rs, false));
}

// `xchg r64, r64`: REX.W 87 with the first operand in ModR/M.reg. No probe names RAX,
// whose short form `REX.W 90+r` is a different encoding of the same swap.
InferResult infer_xchg_rr_64(const char* mnemonic) {
    const MixedRRRegs rd  = { "rbx", "rcx", "r9", 3, 1, 9 };
    const MixedRRRegs rs1 = { "rdx", "rsi", "r9", 2, 6, 9 };
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0, true, rd, rs1, false));
}

InferResult infer_sse_pd_rr(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0x66, false, kXmmRd, kXmmRs, false));
}

InferResult infer_sse_np_rr(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0, false, kXmmRd, kXmmRs, false));
}

// MOVQ uses REX.W (VEX.W), MOVD doesn't. Detect by the mnemonic's width letter, at `at`:
// 3 in `mov[d|q]`, 4 in `vmov[d|q]`.
static bool is_movq(const char* mnemonic, size_t at) {
    return mnemonic[at] == 'q' || mnemonic[at] == 'Q';
}

InferResult infer_xmm_from_gpr(const char* mnemonic) {
    const bool q = is_movq(mnemonic, 3);
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0x66, q, kXmmRd, q ? kGpr64 : kGpr32,
                                          false));
}

InferResult infer_gpr_from_xmm(const char* mnemonic) {
    // GPR <- XMM direction (MOVD_RX, MOVQ_RX).
    // FASM syntax: `movd eax, xmm0` -- dst (GPR) first, src (XMM) second.
    // Encoding: prefix 0x66, opcode 0x0F 0x7E, ModR/M.reg = XMM low3,
    //           ModR/M.rm = GPR low3.
    //
    // In Phorm IR : rd is the GPR (destination of the move), rs1 is
    // the XMM (source). We probe with snippet `<mn> <rd>, <rs1>` (which
    // matches FASM's text order for this direction), and tell the
    // engine to set swap_operands=true so the EncRow gets:
    //   modrm_rule  = mod=RegReg | kRegFromRs1   (rs1=XMM goes in reg)
    //   rex_rule    = R from rs1 (XMM), B from rd (GPR)
    const bool q = is_movq(mnemonic, 3);
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0x66, q, q ? kGpr64 : kGpr32, kXmmRd,
                                          true));
}

// cvtsi2sd / cvtsi2ss : destination precision at index 7.
InferResult infer_cvt_to_fp(const char* mnemonic) {
    // Phorm IR's CVTSI2SD_RR / CVTSI2SS_RR contract is "64-bit int
    // source -> FP" : FASM's emitter always passes gprName64(rs1)
    // (the 64-bit register name) so the assembled bytes carry REX.W.
    // Probe with rax/rcx/r9 (64-bit names) to mirror that ; the row
    // ends up with rex_rule = W | R_rd | B_rs1.
    return infer_mixed_rr(mixed_rr_config(mnemonic, sd_ss_prefix(mnemonic[7]), true, kXmmRd,
                                          kGpr64, false));
}

// r32 variants of CVT_TO_FP / CVT_FROM_FP. Same opcode
// as the r64 forms but no REX.W ; source int32 for CVTSI2SS/SD_R32
// and dest int32 for CVTTSS2SI/CVTTSD2SI_R32. Probes with eax / ecx
// / r9d and expects rex_w = false.

InferResult infer_cvt_to_fp_r32(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, sd_ss_prefix(mnemonic[7]), false, kXmmRd,
                                          kGpr32, false));
}

// cvttsd2si / cvttss2si (truncate) : source precision at index 5.
// cvtsd2si  / cvtss2si  (round-per-MXCSR) : source precision at index 4.
// Disambiguate by whether index 3 is 't' (truncate variant).
static uint8_t cvt_from_fp_prefix(const char* mnemonic) {
    const int p_idx = (mnemonic[3] == 't' || mnemonic[3] == 'T') ? 5 : 4;
    return sd_ss_prefix(mnemonic[p_idx]);
}

InferResult infer_cvt_from_fp_r32(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, cvt_from_fp_prefix(mnemonic), false,
                                          kGpr32, kXmmRs, false));
}

InferResult infer_cvt_from_fp(const char* mnemonic) {
    // Phorm IR's CVTTSD2SI_RR / CVTTSS2SI_RR contract is "FP -> 64-bit int":
    // irgen always treats the result as a 64-bit signed value (narrowing to
    // i8/i16/i32 is handled separately afterward -- see irgen_exprs.cpp), so
    // the encoding MUST carry REX.W. A 32-bit dest (eax) truncates the convert,
    // saturating any double >= 2^31 to 0x80000000 (JIT-only miscompile; the
    // interpreter does a proper 64-bit convert). Mirror infer_cvt_to_fp: probe
    // with rax/rcx/r9 so the row gets rex_rule = W | R_rd | B_rs1.
    return infer_mixed_rr(mixed_rr_config(mnemonic, cvt_from_fp_prefix(mnemonic), true,
                                          kGpr64, kXmmRs, false));
}

InferResult infer_cvt_fp_fp(const char* mnemonic) {
    // cvtsd2ss / cvtss2sd : source precision at index 4
    // (c-v-t-s-{d|s}-2-s-{s|d}).
    return infer_mixed_rr(mixed_rr_config(mnemonic, sd_ss_prefix(mnemonic[4]), false, kXmmRd,
                                          kXmmRs, false));
}

// ============================================================================
// Memory-form inference (MOV_RM / ADD_RM / ... / MOV_MR / LEA)
// ============================================================================

struct InferMemConfig {
    const char* mnemonic;
    uint8_t     size;
    // The "value" register (rd for load, rs1 for store). Format-specific
    // baseline / low-vary / hi-vary names per size.
    const char* val_baseline;
    const char* val_low;
    const char* val_hi;
    // The "base" register goes in r/m. Always rcx-class.
    const char* base_baseline;   // "rcx"-equivalent at this size
    const char* base_low;        // "rdx"-equivalent
    const char* base_hi;         // "r9"-equivalent
    uint8_t     expected_prefix;
    bool        expect_rex_w;
    bool        is_store;        // build snippet `<mn> [base], val` vs
                                 // `<mn> val, [base]`
    // Size keyword before the memory operand ("byte " / "word " / "dword "), or "" when
    // the register operand already implies the width. An extending load needs it:
    // `movzx rax, [rcx]` does not say what it reads.
    const char* mem_ptr;
    // Displacement to probe with. The chosen value also dictates the
    // mod-field FASM picks and therefore the bytes the parser expects :
    //   0       -> mod=00, no disp bytes
    //   in i8   -> mod=01, 1 disp byte
    //   > i8    -> mod=10, 4 disp bytes
    // The caller assigns the matching Predicate to the resulting row.
    int64_t     probe_disp;
};

// The three displacement forms EVERY memory row is probed in, most specific first, so the
// encoder picks the shortest encoding the instruction's displacement allows. One table for
// the GPR, SSE and VEX memory builders alike: a kind probed only at disp32 wrote `[rsp]` as
// `[rsp + 0x00000000]`.
struct DispForm {
    int64_t     disp;        // the probe displacement that elicits the form
    ModRm::Mod  mod;
    uint8_t     modBits;
    uint8_t     dispBytes;
    Predicate   predicate;
    const char* suffix;      // appended to `[base`: "" / " + 0x10" / " + 0x10000"
};
static const DispForm kDispForms[3] = {
    { 0,       ModRm::Mod::MemNoDisp, 0b00, 0, Predicate::DISP_ZERO_BASE_OK, ""           },
    { 0x10,    ModRm::Mod::MemDisp8,  0b01, 1, Predicate::DISP_FITS_I8,      " + 0x10"    },
    { 0x10000, ModRm::Mod::MemDisp32, 0b10, 4, Predicate::ALWAYS,            " + 0x10000" },
};

// Where the parts of a probed `[prefix] [REX] opcode ModR/M [disp] [imm]` encoding sit.
struct MemLayout {
    size_t opcode_start;
    size_t opcode_len;
    size_t modrm_offset;
    size_t disp_offset;
    size_t imm_offset;
};

// Split probe `B` -- whose prefix and REX end at `cur` -- into a MemLayout, given the
// displacement form it was probed in (`probe_disp` the value) and the trailing `imm_bytes`.
// Checks that the opcode is 1..`max_opcode_len` bytes, that the disp bytes decode back to
// `probe_disp`, and that ModR/M.mod is the form's; false with the reason in `why` (the
// caller prefixes the instruction).
static bool locate_mem_layout(const std::vector<uint8_t>& B, size_t cur, const DispForm& df,
                              int64_t probe_disp, size_t imm_bytes, size_t max_opcode_len,
                              MemLayout& out, std::string& why) {
    if (B.size() < cur + 1 + df.dispBytes + imm_bytes) {
        set_error(why, "length %zu too small for opcode+ModR/M+disp%u+imm%zu", B.size(),
                  df.dispBytes, imm_bytes);
        return false;
    }
    out.imm_offset   = B.size() - imm_bytes;
    out.disp_offset  = out.imm_offset - df.dispBytes;
    out.modrm_offset = out.disp_offset - 1;
    out.opcode_start = cur;
    out.opcode_len   = out.modrm_offset - cur;
    if (out.opcode_len < 1 || out.opcode_len > max_opcode_len) {
        set_error(why, "derived opcode_len = %zu, expected 1..%zu", out.opcode_len,
                  max_opcode_len);
        return false;
    }
    const int64_t disp_val = read_signed_le(B, out.disp_offset, df.dispBytes);
    if (disp_val != probe_disp) {
        set_error(why, "disp bytes decode to %lld, expected %lld "
                  "(FASM may have picked a different mod form)",
                  static_cast<long long>(disp_val), static_cast<long long>(probe_disp));
        return false;
    }
    const uint8_t mod_bits = B[out.modrm_offset] >> 6;
    if (mod_bits != df.modBits) {
        set_error(why, "ModR/M mod=%u, expected %u", mod_bits, df.modBits);
        return false;
    }
    return true;
}

// The one-row cell `s`, probed in displacement form `vi`, appended to `merged` as that form's
// variant. Its probes are tagged with the variant so the self-check re-encodes through the
// right row.
static void merge_disp_variant(SubInfer& merged, SubInfer& s, uint8_t vi) {
    s.variants[0].predicate = kDispForms[vi].predicate;
    for (auto& pr : s.probes) pr.variant_idx = vi;
    merged.variants.push_back(s.variants[0]);
    merged.probes.insert(merged.probes.end(), s.probes.begin(), s.probes.end());
}

// The form FASM picks for `[base + disp]`: no disp for 0, a disp8 in [-128, 127], a disp32
// otherwise.
static const DispForm& disp_form(int64_t disp) {
    if (disp == 0) return kDispForms[0];
    if (disp >= -128 && disp <= 127) return kDispForms[1];
    return kDispForms[2];
}

// `<ptr>[base]`, or `<ptr>[base + disp]`. A disp of 0 writes no "+ 0", so FASM emits the
// mod=00 form; any other picks the smallest disp width that fits. `ptr` is "" or a size
// keyword ("qword ").
static std::string mem_operand(const char* ptr, const char* base, int64_t disp) {
    std::string s = std::string(ptr) + "[" + base;
    if (disp != 0) s += " + " + std::to_string(disp);
    return s + "]";
}

static SubInfer infer_mem_at_size(const InferMemConfig& cfg,
                                  std::string& error) {
    SubInfer sub = new_sub(cfg.size, error);

    struct Probe {
        const char*          label;
        const char*          val;
        const char*          base;
        int                  val_idx;
        int                  base_idx;
        std::vector<uint8_t> bytes;
    };

    Probe probes[] = {
        { "baseline", cfg.val_baseline, cfg.base_baseline, 0, 1, {} },
        { "val_low",  cfg.val_low,      cfg.base_baseline, 2, 1, {} },
        { "val_hi",   cfg.val_hi,       cfg.base_baseline, 9, 1, {} },
        { "base_low", cfg.val_baseline, cfg.base_low,      0, 2, {} },
        { "base_hi",  cfg.val_baseline, cfg.base_hi,       0, 9, {} },
    };

    // The addressing form we're probing (mod, trailing disp bytes), from probe_disp.
    const DispForm& df = disp_form(cfg.probe_disp);

    for (auto& p : probes) {
        const std::string addr = mem_operand(cfg.mem_ptr, p.base, cfg.probe_disp);
        const std::string snippet = cfg.is_store
            ? std::string(cfg.mnemonic) + " " + addr + ", " + p.val
            : std::string(cfg.mnemonic) + " " + p.val + ", " + addr;
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }

    const std::vector<uint8_t>& B0 = probes[0].bytes;

    // ---- Locate prefix / REX / opcode / ModR/M / disp ----
    size_t cur = 0;
    if (cfg.expected_prefix != 0) {
        if (B0[cur] != cfg.expected_prefix) {
            set_error(error, "`%s` mem size=%u: byte 0 = 0x%02X, expected prefix 0x%02X",
                cfg.mnemonic, cfg.size, B0[cur], cfg.expected_prefix);
            return sub;
        }
        ++cur;
    }

    bool has_baseline_rex = (B0[cur] & 0xF0) == 0x40;
    size_t rex_offset_b = cur;
    if (has_baseline_rex) ++cur;

    if (cfg.expect_rex_w && !has_baseline_rex) {
        error = std::string("`") + cfg.mnemonic + "` mem: expected REX.W";
        return sub;
    }
    if (cfg.expect_rex_w && (B0[rex_offset_b] & 0x48) != 0x48) {
        set_error(error, "`%s` mem size=%u: baseline REX = 0x%02X, expected REX.W (0x48)",
            cfg.mnemonic, cfg.size, B0[rex_offset_b]);
        return sub;
    }

    // Expect: <opcode_byte(s)> <ModR/M> <disp(0/1/4 bytes per probe_disp)>.
    MemLayout lay;
    std::string why;
    if (!locate_mem_layout(B0, cur, df, cfg.probe_disp, 0, 3, lay, why)) {
        fail_at(error, cfg.mnemonic, cfg.size, "%s", why.c_str());
        return sub;
    }
    const size_t modrm_offset = lay.modrm_offset;
    const size_t opcode_start = lay.opcode_start;
    const size_t opcode_len   = lay.opcode_len;

    uint8_t mr0 = B0[modrm_offset];
    uint8_t reg_b = (mr0 >> 3) & 0x07;
    uint8_t rm_b  = mr0 & 0x07;
    // For load : reg=val (rd), rm=base (rs1).
    // For store: reg=val (rs1), rm=base (rd).
    // Either way, reg field tracks val low3, rm tracks base low3.
    if (reg_b != 0) {           // rax low3 = 000
        fail_at(error, cfg.mnemonic, cfg.size,
            "baseline ModR/M.reg = %u (expected 0 / rax)", reg_b);
        return sub;
    }
    if (rm_b != 1) {            // rcx low3 = 001
        fail_at(error, cfg.mnemonic, cfg.size,
            "baseline ModR/M.rm = %u (expected 1 / rcx)", rm_b);
        return sub;
    }

    // val_low probe : ModR/M.reg should change to 2 (rdx).
    uint8_t mr_val_lo = probes[1].bytes[modrm_offset];
    if (((mr_val_lo >> 3) & 7) != 2) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "val_low ModR/M.reg = %u, expected 2 (rdx)", (mr_val_lo >> 3) & 7);
        return sub;
    }

    // base_low probe : ModR/M.rm should change to 2 (rdx).
    uint8_t mr_base_lo = probes[3].bytes[modrm_offset];
    if ((mr_base_lo & 7) != 2) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "base_low ModR/M.rm = %u, expected 2 (rdx)", mr_base_lo & 7);
        return sub;
    }

    // ---- Populate EncRow ----
    // val (rd for load, rs1 for store) goes in reg field.
    // base (rs1 for load, rd for store) goes in r/m field.
    EncRow& row = gpr_row(sub, cfg.expected_prefix, &B0[opcode_start], opcode_len,
                          cfg.expect_rex_w, cfg.is_store ? (RexBit::R_rs1 | RexBit::B_rd)
                                                         : (RexBit::R_rd | RexBit::B_rs1));

    row.has_modrm = true;
    uint8_t modrm_rule = static_cast<uint8_t>(df.mod);
    if (cfg.is_store) modrm_rule |= ModRm::kRegFromRs1;
    row.modrm_rule = modrm_rule;

    row.disp_size = df.dispBytes;

    sub.probes.reserve(5);
    for (const auto& p : probes) {
        // For self-check, fill rd/rs1 per LOAD or STORE convention:
        // load  -> rd=val, rs1=base
        // store -> rd=base, rs1=val
        ProbeRecord rec = cfg.is_store
            ? ProbeRecord{ p.base_idx, p.val_idx, 0, cfg.probe_disp, p.bytes }
            : ProbeRecord{ p.val_idx, p.base_idx, 0, cfg.probe_disp, p.bytes };
        // Encoder-canonical, matching the fill just above: base in rd for a
        // store, rs1 for a load. NOT the row's declared mem_base_pos -- the
        // SSE load-fused rows (ADDSD_RM_MEM et al.) declare Rs2 for their
        // semantic 3-operand shape but are probed in this canonical one.
        rec.base_pos = cfg.is_store ? MemBasePos::Rd : MemBasePos::Rs1;
        sub.probes.push_back(std::move(rec));
    }

    return sub;
}

// Probe one cell with all three disp variants and merge into a single
// SubInfer. Variants are stored most-specific-first :
//   [0] DISP_ZERO_BASE_OK   (mod=00, no disp bytes)
//   [1] DISP_FITS_I8        (mod=01, 1 disp byte)
//   [2] ALWAYS              (mod=10, 4 disp bytes)
// Probes record the disp value used so the self-check re-encodes
// through the matching variant.

// A VEX memory probe's ModR/M mod and trailing displacement, checked against `form`.
// `dispOff` is where the displacement starts (after ModR/M, and SIB when present).
// Returns the diagnostic, empty when the probe has the form.
static std::string check_vex_mem_disp(const std::vector<uint8_t>& bytes, size_t modrmOff,
                                      size_t dispOff, const DispForm& form,
                                      const char* mnemonic) {
    char buf[220];
    const uint8_t mod = static_cast<uint8_t>((bytes[modrmOff] >> 6) & 0b11);
    if (mod != form.modBits) {
        std::snprintf(buf, sizeof(buf), "`%s` VEX mem: ModR/M mod=%u, expected %u for disp 0x%llx",
                      mnemonic, mod, form.modBits, static_cast<unsigned long long>(form.disp));
        return buf;
    }
    if (bytes.size() < dispOff + form.dispBytes) {
        std::snprintf(buf, sizeof(buf), "`%s` VEX mem: %zu bytes, too short for a %u-byte disp",
                      mnemonic, bytes.size(), form.dispBytes);
        return buf;
    }
    const int64_t disp = read_signed_le(bytes, dispOff, form.dispBytes);
    if (disp != form.disp) {
        std::snprintf(buf, sizeof(buf), "`%s` VEX mem: disp decodes to 0x%llx, expected 0x%llx",
                      mnemonic, static_cast<unsigned long long>(disp),
                      static_cast<unsigned long long>(form.disp));
        return buf;
    }
    return "";
}

static SubInfer infer_mem_cell_with_disp_variants(InferMemConfig base_cfg,
                                                  std::string& error) {
    SubInfer merged{};
    merged.size = base_cfg.size;

    for (uint8_t vi = 0; vi < 3; ++vi) {
        InferMemConfig cfg = base_cfg;
        cfg.probe_disp = kDispForms[vi].disp;
        std::string err;
        SubInfer s = infer_mem_at_size(cfg, err);
        if (!err.empty()) {
            error = std::string("`") + base_cfg.mnemonic +
                    "` mem size=" + std::to_string(base_cfg.size) +
                    " variant " + std::to_string(static_cast<int>(vi)) +
                    " (disp=" + std::to_string(cfg.probe_disp) +
                    ") : " + err;
            return merged;
        }
        merge_disp_variant(merged, s, vi);
    }
    return merged;
}

// Helper to assemble configs for the 4 sizes.
static InferResult infer_mem_by_size_impl(const char* mnemonic,
                                          bool is_store,
                                          bool include_size_1) {
    struct WidthRow {
        uint8_t     size;
        const char* val_b; const char* val_l; const char* val_h;
        const char* base_b; const char* base_l; const char* base_h;
        uint8_t     prefix;
        bool        rex_w;
    };
    const WidthRow rows[] = {
        { 1, "al", "dl",  "r9b", "rcx", "rdx", "r9", 0,    false },
        { 2, "ax", "dx",  "r9w", "rcx", "rdx", "r9", 0x66, false },
        { 4, "eax","edx", "r9d", "rcx", "rdx", "r9", 0,    false },
        { 8, "rax","rdx", "r9",  "rcx", "rdx", "r9", 0,    true  },
    };

    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (const auto& w : rows) {
        if (!include_size_1 && w.size == 1) {
            // Still need a placeholder slot: the dispatcher's log2-indexed
            // enc_row() expects BY_SIZE's 4-row layout. A 0-byte EncRow at
            // size=1 emits nothing if ever dispatched (caller error); these
            // ops have no byte form.
            r.subs.push_back(placeholder_cell());
            continue;
        }
        InferMemConfig cfg{
            mnemonic, w.size,
            w.val_b, w.val_l, w.val_h,
            w.base_b, w.base_l, w.base_h,
            w.prefix, w.rex_w, is_store, /*mem_ptr=*/"",
            /*probe_disp=*/0   // filled in per-variant inside the helper
        };
        std::string err;
        SubInfer sub = infer_mem_cell_with_disp_variants(cfg, err);
        if (!err.empty()) return fail(err);
        r.subs.push_back(std::move(sub));
    }
    return r;
}

InferResult infer_mem_load_by_size(const char* mnemonic) {
    return infer_mem_by_size_impl(mnemonic, /*is_store=*/false, /*incl_1=*/true);
}

InferResult infer_mem_store_by_size(const char* mnemonic) {
    return infer_mem_by_size_impl(mnemonic, /*is_store=*/true, /*incl_1=*/true);
}

InferResult infer_mem_load_no_byte_by_size(const char* mnemonic) {
    return infer_mem_by_size_impl(mnemonic, /*is_store=*/false, /*incl_1=*/false);
}

InferResult infer_mem_store_no_byte_by_size(const char* mnemonic) {
    return infer_mem_by_size_impl(mnemonic, /*is_store=*/true, /*incl_1=*/false);
}

// MOVX_RM : the extending memory load, the memory-source sibling of MOVX_RR. Six
// BY_SIZE_SIGNED cells in the dispatcher's `src_log2 * 2 + signed` order, each with the
// three displacement forms. The destination is the full 64-bit register (REX.W), except
// (4, unsigned), where `mov r32` zero-extends. Each cell names its own FASM mnemonic;
// the table's is a tag.
InferResult infer_mem_load_extend(const char* /*mnemonic*/) {
    struct Cell {
        uint8_t     size;
        const char* mnemonic;
        const char* val_b; const char* val_l; const char* val_h;
        const char* mem_ptr;
        bool        rex_w;
    };
    const Cell cells[] = {
        { 1, "movzx",  "rax", "rdx", "r9",  "byte ",  true  },
        { 1, "movsx",  "rax", "rdx", "r9",  "byte ",  true  },
        { 2, "movzx",  "rax", "rdx", "r9",  "word ",  true  },
        { 2, "movsx",  "rax", "rdx", "r9",  "word ",  true  },
        { 4, "mov",    "eax", "edx", "r9d", "dword ", false },
        { 4, "movsxd", "rax", "rdx", "r9",  "dword ", true  },
    };
    InferResult r;
    r.ok = true;
    r.subs.reserve(6);
    for (const Cell& c : cells) {
        InferMemConfig cfg{
            c.mnemonic, c.size,
            c.val_b, c.val_l, c.val_h,
            "rcx", "rdx", "r9",
            /*prefix=*/0, c.rex_w, /*is_store=*/false, c.mem_ptr,
            /*probe_disp=*/0   // filled in per-variant inside the helper
        };
        std::string err;
        SubInfer sub = infer_mem_cell_with_disp_variants(cfg, err);
        if (!err.empty()) return fail(err);
        sub.size = 0;   // not meaningful for BY_SIZE_SIGNED sub-rows
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// ============================================================================
// MEM_ONLY_FIXED_DIGIT -- single-memory-operand ops with a fixed /digit
// ============================================================================
//
// Covers STMXCSR_M / LDMXCSR_M (0F AE /digit), FNSTCW_M / FLDCW_M (D9 /
// digit), PUSH_M (FF /6), PREFETCH*_M (0F 18 /digit). Shape : <mn> [base + disp]. There's no
// register operand -- ModR/M.reg is fixed by FASM at the value the
// instruction's opcode-group entry mandates, and ModR/M.rm carries the
// base register. We probe three base registers (rcx, rdx, r9) to
// resolve the REX rules, and three disp values to emit the three
// dispatcher rows (DISP_ZERO_BASE_OK / DISP_FITS_I8 / ALWAYS).
//
// Stored at size=8 (a single cell) since the operand size is fixed by
// the instruction semantics (32-bit MXCSR, 16-bit CW, 64-bit push) and
// doesn't vary with the encoder's "size" axis.


struct InferMemOnlyConfig {
    const char* mnemonic;
    int64_t     probe_disp;
    bool        base_in_rs1;   // a load's slot, else rd
};

// One base register a memory kind is probed with, and the bytes FASM gave for it.
struct MemBaseProbe {
    const char*          label;
    const char*          base;
    int                  base_idx;
    std::vector<uint8_t> bytes;
};

// The three bases every memory kind probes : rcx (low3 001, no REX.B), rdx (low3 010,
// proves rm tracks the base), r9 (low3 001 but REX.B set, proves the REX rule).
static void init_base_probes(MemBaseProbe (&probes)[3]) {
    probes[0] = { "baseline", "rcx", 1, {} };
    probes[1] = { "base_low", "rdx", 2, {} };
    probes[2] = { "base_hi",  "r9",  9, {} };
}

static SubInfer infer_mem_only_at_size(const InferMemOnlyConfig& cfg,
                                       std::string& error) {
    SubInfer sub = new_sub(8, error);

    MemBaseProbe probes[3];
    init_base_probes(probes);

    const DispForm& df = disp_form(cfg.probe_disp);

    for (auto& p : probes) {
        const std::string snippet = std::string(cfg.mnemonic) + " " +
                                    mem_operand("", p.base, cfg.probe_disp);
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }

    const std::vector<uint8_t>& B0 = probes[0].bytes;

    // No mandatory prefix supported for these ops.
    size_t cur = 0;
    bool has_baseline_rex = (B0[cur] & 0xF0) == 0x40;
    if (has_baseline_rex) ++cur;

    MemLayout lay;
    std::string why;
    if (!locate_mem_layout(B0, cur, df, cfg.probe_disp, 0, 3, lay, why)) {
        set_error(error, "`%s`: %s", cfg.mnemonic, why.c_str());
        return sub;
    }
    const size_t modrm_offset = lay.modrm_offset;
    const size_t opcode_start = lay.opcode_start;
    const size_t opcode_len   = lay.opcode_len;

    // ModR/M : rm == rcx low3 (1), reg == fixed /digit.
    uint8_t mr0 = B0[modrm_offset];
    uint8_t fixed_digit = (mr0 >> 3) & 0x07;
    uint8_t rm_b        = mr0 & 0x07;
    if (rm_b != 1) {
        set_error(error, "`%s`: baseline ModR/M.rm = %u, expected 1 (rcx low3)",
            cfg.mnemonic, rm_b);
        return sub;
    }

    // base_low probe : rm should change to 2 (rdx low3).
    uint8_t mr_base_lo = probes[1].bytes[modrm_offset];
    if ((mr_base_lo & 7) != 2) {
        set_error(error, "`%s`: base_low ModR/M.rm = %u, expected 2 (rdx)",
            cfg.mnemonic, (mr_base_lo & 7));
        return sub;
    }
    if (((mr_base_lo >> 3) & 7) != fixed_digit) {
        set_error(error, "`%s`: /digit drifted between baseline (%u) and base_low (%u)",
            cfg.mnemonic, fixed_digit, (mr_base_lo >> 3) & 7);
        return sub;
    }

    // base_hi probe (r9) : forces REX.B = 1, ModR/M.rm low3 stays 001
    // (r9 low3 == 001). The diff is a REX byte sized 0x41 (REX.B) where
    // baseline had no REX.
    const std::vector<uint8_t>& Bh = probes[2].bytes;
    bool hi_has_rex = (Bh[0] & 0xF0) == 0x40;
    if (!hi_has_rex) {
        set_error(error, "`%s`: base_hi probe missing REX (expected REX.B for r9)",
            cfg.mnemonic);
        return sub;
    }
    uint8_t hi_rex = Bh[0];
    if ((hi_rex & 0x01) == 0) {       // REX.B is bit 0
        set_error(error, "`%s`: base_hi REX = 0x%02X, REX.B not set",
            cfg.mnemonic, hi_rex);
        return sub;
    }

    // Build the row.
    EncRow row{};
    row.opcode_len = static_cast<uint8_t>(opcode_len);
    for (size_t i = 0; i < opcode_len; ++i) {
        row.opcode[i] = B0[opcode_start + i];
    }
    row.prefix       = 0;
    // REX rule : REX.B sources from the base register's slot, instr.rd
    // (the dispatcher's kRegFromRs1 below sets rm = rd, not rs1) or rs1.
    // REX.W is only required if FASM kept it in the baseline ; for the
    // ops on this kind it doesn't (PUSH defaults to 64-bit in 64-bit mode).
    bool baseline_has_w = has_baseline_rex && (B0[0] & 0x08) != 0;
    row.rex_rule = cfg.base_in_rs1 ? RexBit::B_rs1 : RexBit::B_rd;
    if (baseline_has_w) row.rex_rule |= RexBit::W;
    row.has_modrm    = true;
    // ModR/M rule : fixed /digit in reg field (kRegIsExtBit), rm from rs1
    // or, with the kRegFromRs1 swap, which the dispatcher reads as "rm
    // from rd", from rd, and mod selecting the disp variant. The
    // dispatcher's predicate gates this row to the matching disp shape.
    row.modrm_rule = ModRm::make_with_ext(df.mod, fixed_digit);
    if (!cfg.base_in_rs1) row.modrm_rule |= ModRm::kRegFromRs1;
    row.imm_size      = 0;
    row.disp_size     = df.dispBytes;
    row.reg_in_opcode = 0;
    row.vex_info      = 0;
    row.predicate     = Predicate::ALWAYS;  // overwritten by caller per variant

    sub.variants.push_back(row);
    sub.probes.reserve(3);
    // ProbeRecord shape : {rd_idx, rs1_idx, imm, disp, fasm_bytes}. The
    // base register goes into rs1_idx as a load's does, or into rd_idx
    // (matching the MOV_MR / MEM_STORE family's convention), where the
    // self-check + downstream emit_synth callers both pass it.
    for (auto& p : probes) {
        ProbeRecord rec{ cfg.base_in_rs1 ? 0 : p.base_idx, cfg.base_in_rs1 ? p.base_idx : 0, 0,
                         cfg.probe_disp, p.bytes };
        rec.base_pos = cfg.base_in_rs1 ? MemBasePos::Rs1 : MemBasePos::Rd;
        sub.probes.push_back(std::move(rec));
    }
    return sub;
}

static SubInfer infer_mem_only_cell_with_disp_variants(const char* mnemonic, bool base_in_rs1,
                                                       std::string& error) {
    SubInfer merged{};
    merged.size = 8;

    for (uint8_t vi = 0; vi < 3; ++vi) {
        InferMemOnlyConfig cfg{ mnemonic, kDispForms[vi].disp, base_in_rs1 };
        std::string err;
        SubInfer s = infer_mem_only_at_size(cfg, err);
        if (!err.empty()) {
            error = std::string("`") + mnemonic +
                    "` mem-only variant " + std::to_string(static_cast<int>(vi)) +
                    " (disp=" + std::to_string(cfg.probe_disp) +
                    ") : " + err;
            return merged;
        }
        merge_disp_variant(merged, s, vi);
    }
    return merged;
}


InferResult infer_mem_only_fixed_digit(const char* mnemonic, MemBasePos base_pos) {
    InferResult r;
    r.ok = true;
    r.subs.reserve(1);

    std::string err;
    SubInfer sub = infer_mem_only_cell_with_disp_variants(mnemonic, base_pos == MemBasePos::Rs1, err);
    if (!err.empty()) return fail(err);
    r.subs.push_back(std::move(sub));
    return r;
}

// ============================================================================
// MI_BY_SIZE / MI_BY_SIZE_GROUP1 -- memory destination + immediate
// ============================================================================
//
// `mov qword [rcx + disp], imm` / `cmp dword [rcx + disp], imm` : an ALU
// op or a move whose destination is MEMORY and whose only source is an
// immediate. There is no register source, so ModR/M.reg is the fixed
// /digit the opcode group mandates (MOV = /0 on C6/C7, CMP = /7 on
// 80/81/83) and ModR/M.rm carries the base register -- the same
// store-shaped wiring MEM_ONLY_FIXED_DIGIT uses, with a trailing
// immediate bolted on.
//
// These are the forms that let a spill slot be written or compared
// without first materialising the value in a register (`movq $0,
// -32(%rbp)`, `cmpq $4, -216(%rbp)`).
//
// The form varies along TWO INDEPENDENT AXES, which is why Predicate is
// a conjunction mask rather than a scalar tag :
//
//   disp shape : mod=00 [base] / mod=01 [base+disp8] / mod=10 [base+disp32]
//   imm width  : full width (C7 / 81), or -- for the Group-1 ALU ops
//                only -- the sign-extended imm8 short form (83 /digit)
//
// A Group-1 cell therefore holds the 3x2 cross product ordered
// short-imm-first, and a MOV cell holds just the 3 disp variants at
// full immediate width. Size 1 has no short form in either family (its
// immediate is already one byte), so its cell carries 3 variants and
// the emitter pads it out to the family's variants_per_cell.


struct InferMIConfig {
    const char* mnemonic;
    uint8_t     size;
    const char* size_keyword;    // "byte"/"word"/"dword"/"qword"
    int64_t     probe_disp;
    int64_t     imm_value;
    uint8_t     imm_width;       // expected imm byte count
    uint8_t     expected_prefix; // 0x66 for size=2, else 0
};

static SubInfer infer_mi_at_size(const InferMIConfig& cfg,
                                 std::string& error) {
    SubInfer sub = new_sub(cfg.size, error);

    MemBaseProbe probes[3];
    init_base_probes(probes);

    const DispForm& df = disp_form(cfg.probe_disp);

    for (auto& p : probes) {
        const std::string snippet = std::string(cfg.mnemonic) + " " + cfg.size_keyword + " " +
                                    mem_operand("", p.base, cfg.probe_disp) + ", " +
                                    std::to_string(cfg.imm_value);
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }

    const std::vector<uint8_t>& B0 = probes[0].bytes;

    // ---- Split the baseline : [prefix] [REX] opcode ModR/M [disp] [imm] --
    size_t cur = 0;
    if (cfg.expected_prefix != 0) {
        if (B0.empty() || B0[cur] != cfg.expected_prefix) {
            fail_at(error, cfg.mnemonic, cfg.size,
                "expected mandatory prefix 0x%02X, got 0x%02X", cfg.expected_prefix,
                B0.empty() ? 0 : B0[0]);
            return sub;
        }
        ++cur;
    }
    bool has_baseline_rex = (B0.size() > cur) && ((B0[cur] & 0xF0) == 0x40);
    if (has_baseline_rex) ++cur;

    // No MI form uses an escape opcode, so the opcode is exactly one byte.
    MemLayout lay;
    std::string why;
    if (!locate_mem_layout(B0, cur, df, cfg.probe_disp, cfg.imm_width, 1, lay, why)) {
        fail_at(error, cfg.mnemonic, cfg.size, "%s", why.c_str());
        return sub;
    }
    const size_t modrm_offset = lay.modrm_offset;
    const size_t opcode_start = lay.opcode_start;

    // ---- The imm bytes decode back to the probed imm ---------------------
    // This is the check that catches FASM silently picking a DIFFERENT
    // form than the one this config meant to elicit -- e.g. answering a
    // full-width probe with the imm8 short form, which would leave the
    // row claiming 4 imm bytes while the opcode only reads 1.
    const int64_t imm_val = read_signed_le(B0, lay.imm_offset, cfg.imm_width);
    if (imm_val != cfg.imm_value) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "imm%u bytes decode to %lld, expected %lld "
            "(FASM likely chose a different immediate form)", cfg.imm_width,
            static_cast<long long>(imm_val),
            static_cast<long long>(cfg.imm_value));
        return sub;
    }

    // ---- ModR/M : reg = fixed /digit, rm = base ---------------------------
    uint8_t mr0 = B0[modrm_offset];
    uint8_t fixed_digit = (mr0 >> 3) & 0x07;
    if ((mr0 & 0x07) != 1) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "baseline ModR/M.rm = %u, expected 1 (rcx low3)", (mr0 & 0x07));
        return sub;
    }

    uint8_t mr_base_lo = probes[1].bytes[modrm_offset];
    if ((mr_base_lo & 7) != 2) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "base_low ModR/M.rm = %u, expected 2 (rdx)", (mr_base_lo & 7));
        return sub;
    }
    if (((mr_base_lo >> 3) & 7) != fixed_digit) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "/digit drifted between baseline (%u) and base_low (%u)", fixed_digit, (mr_base_lo >> 3) & 7);
        return sub;
    }

    // base_hi (r9) must add REX.B ; the ModR/M.rm low3 stays 001.
    const std::vector<uint8_t>& Bh = probes[2].bytes;
    size_t hi_rex_at = (cfg.expected_prefix != 0) ? 1 : 0;
    if (Bh.size() <= hi_rex_at || (Bh[hi_rex_at] & 0xF0) != 0x40) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "base_hi probe missing REX (expected REX.B for r9)");
        return sub;
    }
    if ((Bh[hi_rex_at] & 0x01) == 0) {
        fail_at(error, cfg.mnemonic, cfg.size,
            "base_hi REX = 0x%02X, REX.B not set", Bh[hi_rex_at]);
        return sub;
    }

    // ---- Build the row ---------------------------------------------------
    EncRow row{};
    row.opcode_len = 1;
    row.opcode[0]  = B0[opcode_start];
    row.prefix     = cfg.expected_prefix;
    // The base register lives in rd (store shape), so REX.B sources from
    // rd. REX.W is taken from what FASM actually emitted rather than
    // assumed from size==8, so a form that defaults to 64-bit operand
    // size would not get a spurious W.
    bool baseline_has_w =
        has_baseline_rex && (B0[cur - 1] & 0x08) != 0;
    row.rex_rule = RexBit::B_rd;
    if (baseline_has_w) row.rex_rule |= RexBit::W;
    row.has_modrm  = true;
    row.modrm_rule = ModRm::make_with_ext(df.mod, fixed_digit)
                     | ModRm::kRegFromRs1;
    row.imm_size      = cfg.imm_width;
    row.disp_size     = df.dispBytes;
    row.reg_in_opcode = 0;
    row.vex_info      = 0;
    row.predicate     = Predicate::ALWAYS;  // caller stamps the real mask

    sub.variants.push_back(row);
    sub.probes.reserve(3);
    for (auto& p : probes) {
        ProbeRecord rec{ p.base_idx, 0, cfg.imm_value, cfg.probe_disp,
                         p.bytes };
        rec.base_pos = MemBasePos::Rd;
        sub.probes.push_back(std::move(rec));
    }
    return sub;
}

// One (size) cell : the disp x imm cross product, most-specific first.
static SubInfer infer_mi_cell(const char* mnemonic, uint8_t size,
                              const char* size_keyword,
                              uint8_t full_imm_width, bool want_imm8_short,
                              std::string& error) {
    SubInfer merged{};
    merged.size = size;

    // Disp axis: kDispForms, in the order the dispatcher must see it (a zero
    // disp also "fits i8", so the narrower row has to come first).

    // Imm axis. The short form (when it exists) is probed with a value
    // <= 127 ; the full-width form is probed with 0x100 so FASM cannot
    // answer with the sign-extended byte form. Short rows come first so
    // a small immediate takes them.
    struct I { int64_t imm; uint8_t width; Predicate pred; };
    I imms[2];
    uint8_t imm_count = 0;
    if (want_imm8_short) {
        imms[imm_count++] = { 0x05, 1, Predicate::IMM_FITS_I8 };
    }
    imms[imm_count++] = {
        (full_imm_width == 1) ? 0x42 : 0x100, full_imm_width,
        Predicate::ALWAYS
    };

    uint8_t vi = 0;
    for (uint8_t ii = 0; ii < imm_count; ++ii) {
        for (const DispForm& d : kDispForms) {
            InferMIConfig cfg{ mnemonic, size, size_keyword, d.disp,
                               imms[ii].imm, imms[ii].width,
                               (size == 2) ? uint8_t{0x66} : uint8_t{0} };
            std::string err;
            SubInfer s = infer_mi_at_size(cfg, err);
            if (!err.empty()) {
                error = std::string("`") + mnemonic + "` MI size=" +
                        std::to_string(static_cast<int>(size)) +
                        " variant " + std::to_string(static_cast<int>(vi)) +
                        " : " + err;
                return merged;
            }
            s.variants[0].predicate = imms[ii].pred | d.predicate;
            for (auto& pr : s.probes) pr.variant_idx = vi;
            merged.variants.push_back(s.variants[0]);
            merged.probes.insert(merged.probes.end(),
                                 s.probes.begin(), s.probes.end());
            ++vi;
        }
    }
    return merged;
}


InferResult infer_mi_by_size(const char* mnemonic, bool group1) {
    struct S { uint8_t size; const char* keyword; uint8_t full_imm_width; };
    // Size 8's immediate is a sign-extended imm32 -- x86 has no
    // 64-bit-immediate memory-destination form.
    const S sizes[] = {
        { 1, "byte",  1 },
        { 2, "word",  2 },
        { 4, "dword", 4 },
        { 8, "qword", 4 },
    };

    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (const S& s : sizes) {
        // The imm8 short form exists only for the Group-1 ALU opcodes
        // (0x83), and only where the full immediate is wider than a
        // byte -- at size 1 the two forms would be the same encoding.
        bool want_short = group1 && s.full_imm_width > 1;
        std::string err;
        SubInfer sub = infer_mi_cell(mnemonic, s.size, s.keyword,
                                     s.full_imm_width, want_short, err);
        if (!err.empty()) return fail(err);
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// ============================================================================
// MOV reg, imm -- reg-in-opcode + imm form
// ============================================================================


struct InferMovRIConfig {
    uint8_t     size;
    const char* rax_name;  // e.g. "al"/"ax"/"eax"/"rax"
    const char* rcx_name;
    const char* r9_name;
    int64_t     imm_value;
    uint8_t     imm_width;
    uint8_t     expected_prefix;
    bool        expect_rex_w;
};

static SubInfer infer_mov_ri_reg_imm_at_size(const char* mnemonic,
                                             const InferMovRIConfig& cfg,
                                             std::string& error) {
    SubInfer sub{};
    sub.size = cfg.size;

    struct Probe {
        const char*          rd;
        int                  rd_idx;
        std::vector<uint8_t> bytes;
    };
    Probe probes[] = {
        { cfg.rax_name, 0, {} },
        { cfg.rcx_name, 1, {} },
        { cfg.r9_name,  9, {} },
    };

    char snippet[256];
    for (auto& p : probes) {
        std::snprintf(snippet, sizeof(snippet),
            "%s %s, %lld", mnemonic, p.rd,
            static_cast<long long>(cfg.imm_value));
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }

    const std::vector<uint8_t>& Brax = probes[0].bytes;
    size_t cur = 0;
    if (cfg.expected_prefix != 0) {
        if (Brax[cur] != cfg.expected_prefix) {
            set_error(error, "`%s` size=%u: byte 0 = 0x%02X, expected prefix 0x%02X",
                mnemonic, cfg.size, Brax[cur], cfg.expected_prefix);
            return sub;
        }
        ++cur;
    }

    bool has_baseline_rex = (Brax[cur] & 0xF0) == 0x40;
    size_t rex_offset = cur;
    if (has_baseline_rex) ++cur;
    if (cfg.expect_rex_w && !has_baseline_rex) {
        error = std::string("`") + mnemonic + "` MOV_RI: expected REX.W";
        return sub;
    }

    // Layout: <opcode_base+0> <imm>. Length = cur + 1 + imm_width.
    if (Brax.size() != cur + 1 + cfg.imm_width) {
        set_error(error, "`%s` size=%u: rax probe length %zu, expected %zu (opcode+imm)",
            mnemonic, cfg.size, Brax.size(), cur + 1 + cfg.imm_width);
        return sub;
    }
    uint8_t base = Brax[cur];

    // rcx probe: same base | 1.
    const std::vector<uint8_t>& Brcx = probes[1].bytes;
    if (Brcx.size() != Brax.size() || Brcx[cur] != (base | 0x01)) {
        set_error(error, "`%s` size=%u: rcx opcode byte = 0x%02X, expected 0x%02X",
            mnemonic, cfg.size, Brcx[cur], base | 0x01);
        return sub;
    }

    // r9 probe: REX.B set, opcode base | 1.
    const std::vector<uint8_t>& Br9 = probes[2].bytes;
    if (has_baseline_rex) {
        if (Br9.size() != Brax.size()) {
            set_error(error, "`%s` size=%u: r9 probe length %zu != baseline %zu",
                mnemonic, cfg.size, Br9.size(), Brax.size());
            return sub;
        }
        if ((Br9[rex_offset] ^ Brax[rex_offset]) != 0x01) {
            set_error(error, "`%s` size=%u: r9 REX delta = 0x%02X, expected 0x01",
                mnemonic, cfg.size,
                Br9[rex_offset] ^ Brax[rex_offset]);
            return sub;
        }
    } else {
        if (Br9.size() != Brax.size() + 1) {
            set_error(error, "`%s` size=%u: r9 probe length %zu != baseline+1 %zu",
                mnemonic, cfg.size, Br9.size(), Brax.size() + 1);
            return sub;
        }
        size_t rex_pos = (cfg.expected_prefix != 0) ? 1 : 0;
        if (Br9[rex_pos] != 0x41) {
            set_error(error, "`%s` size=%u: r9 REX = 0x%02X, expected 0x41 (REX.B)",
                mnemonic, cfg.size, Br9[rex_pos]);
            return sub;
        }
    }

    // Verify imm decodes correctly.
    size_t imm_offset = cur + 1;
    const int64_t recovered = read_signed_le(Brax, imm_offset, cfg.imm_width);
    if (recovered != cfg.imm_value) {
        set_error(error, "`%s` size=%u: imm bytes decode to %lld, expected %lld",
            mnemonic, cfg.size,
            static_cast<long long>(recovered),
            static_cast<long long>(cfg.imm_value));
        return sub;
    }

    // Populate EncRow.
    EncRow& row = gpr_row(sub, cfg.expected_prefix, &base, 1, cfg.expect_rex_w, RexBit::B_rd);
    row.reg_in_opcode = 1;
    row.imm_size = cfg.imm_width;

    sub.probes.reserve(3);
    for (const auto& p : probes) {
        sub.probes.push_back({ p.rd_idx, 0, cfg.imm_value, 0, p.bytes });
    }
    return sub;
}


// ============================================================================
// IMUL_RR 2-operand: `imul rd, rs1` -- sizes 2/4/8 (no byte form)
// ============================================================================

InferResult infer_imul_rr_2op(const char* mnemonic) {
    InferResult r;
    r.ok = true;
    r.subs.reserve(4);

    // size=1 : placeholder zero-row.
    r.subs.push_back(placeholder_cell());

    struct Width {
        uint8_t size;
        const char* rd_b; const char* rd_l; const char* rd_h;
        const char* rs1_b; const char* rs1_l; const char* rs1_h;
        uint8_t prefix; bool rex_w;
    };
    const Width widths[] = {
        { 2, "ax", "dx", "r9w", "cx", "dx", "r9w", 0x66, false },
        { 4, "eax","edx","r9d", "ecx","edx","r9d", 0,    false },
        { 8, "rax","rdx","r9",  "rcx","rdx","r9",  0,    true  },
    };
    for (const auto& w : widths) {
        const MixedRRRegs rd  = { w.rd_b,  w.rd_l,  w.rd_h,  0, 2, 9 };
        const MixedRRRegs rs1 = { w.rs1_b, w.rs1_l, w.rs1_h, 1, 2, 9 };
        InferResult sub = infer_mixed_rr(mixed_rr_config(mnemonic, w.prefix, w.rex_w, rd, rs1,
                                                         false));
        if (!sub.ok) return fail(sub.error);
        // sub has one SubInfer; tag its size and append.
        sub.subs[0].size = w.size;
        r.subs.push_back(std::move(sub.subs[0]));
    }
    return r;
}

// ============================================================================
// IMUL_RI 3-operand: `imul rd, rs1, imm` -- sizes 2/4/8
// ============================================================================
//
// Opcode 0x69 + ModR/M(reg=rd, rm=rs1) + imm (imm16 at size=2,
// imm32 at sizes 4/8). FASM picks 0x6B + imm8 sign-extended when the
// imm fits in int8; probe with 0x100 to force the imm16/imm32 form.


struct InferImulRIConfig {
    uint8_t size;
    const char* rd_b;  const char* rd_l;  const char* rd_h;
    const char* rs1_b; const char* rs1_l; const char* rs1_h;
    int64_t imm_value;
    uint8_t imm_width;
    uint8_t prefix;
    bool    expect_rex_w;
};

static SubInfer infer_imul_ri_at_size(const char* mnemonic,
                                      const InferImulRIConfig& cfg,
                                      std::string& error) {
    SubInfer sub{};
    sub.size = cfg.size;

    struct Probe {
        const char* rd; const char* rs1;
        int rd_idx; int rs1_idx;
        std::vector<uint8_t> bytes;
    };
    Probe probes[] = {
        { cfg.rd_b, cfg.rs1_b, 0, 1, {} },
        { cfg.rd_l, cfg.rs1_b, 2, 1, {} },
        { cfg.rd_h, cfg.rs1_b, 9, 1, {} },
        { cfg.rd_b, cfg.rs1_l, 0, 2, {} },
        { cfg.rd_b, cfg.rs1_h, 0, 9, {} },
    };
    char snippet[256];
    for (auto& p : probes) {
        std::snprintf(snippet, sizeof(snippet),
            "%s %s, %s, %lld", mnemonic, p.rd, p.rs1,
            static_cast<long long>(cfg.imm_value));
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }
    const std::vector<uint8_t>& B0 = probes[0].bytes;

    size_t cur = 0;
    if (cfg.prefix != 0) {
        if (B0[cur] != cfg.prefix) {
            set_error(error, "`%s` IMUL_RI size=%u: byte 0 = 0x%02X, expected prefix 0x%02X",
                mnemonic, cfg.size, B0[cur], cfg.prefix);
            return sub;
        }
        ++cur;
    }
    bool has_rex = (B0[cur] & 0xF0) == 0x40;
    size_t rex_off = cur;
    if (has_rex) ++cur;
    if (cfg.expect_rex_w && !has_rex) {
        error = std::string("`") + mnemonic + "` IMUL_RI: expected REX.W";
        return sub;
    }

    // Layout: <opcode> <ModR/M> <imm>.
    if (B0.size() < cur + 1 + 1 + cfg.imm_width) {
        set_error(error, "`%s` IMUL_RI size=%u: length %zu too small",
            mnemonic, cfg.size, B0.size());
        return sub;
    }
    size_t imm_off    = B0.size() - cfg.imm_width;
    size_t modrm_off  = imm_off - 1;
    size_t opcode_off = cur;
    size_t opcode_len = modrm_off - opcode_off;
    if (opcode_len != 1) {
        set_error(error, "`%s` IMUL_RI size=%u: opcode_len=%zu, expected 1 (0x69)",
            mnemonic, cfg.size, opcode_len);
        return sub;
    }
    if (B0[opcode_off] != 0x69) {
        set_error(error, "`%s` IMUL_RI size=%u: opcode = 0x%02X, expected 0x69 (FASM "
            "may have picked the imm8 short form)",
            mnemonic, cfg.size, B0[opcode_off]);
        return sub;
    }
    // Verify imm.
    const int64_t rec = read_signed_le(B0, imm_off, cfg.imm_width);
    if (rec != cfg.imm_value) {
        set_error(error, "`%s` IMUL_RI size=%u: imm decoded to %lld, expected %lld",
            mnemonic, cfg.size,
            static_cast<long long>(rec),
            static_cast<long long>(cfg.imm_value));
        return sub;
    }

    // ModR/M : mod=11, reg = rd low3 (rax=0), rm = rs1 low3 (rcx=1).
    uint8_t mr0 = B0[modrm_off];
    if ((mr0 >> 6) != 0b11) {
        error = std::string("`") + mnemonic + "` IMUL_RI: ModR/M mod != 11";
        return sub;
    }
    if (((mr0 >> 3) & 7) != 0) {
        error = std::string("`") + mnemonic + "` IMUL_RI: baseline ModR/M.reg != 0 (rax)";
        return sub;
    }
    if ((mr0 & 7) != 1) {
        error = std::string("`") + mnemonic + "` IMUL_RI: baseline ModR/M.rm != 1 (rcx)";
        return sub;
    }

    const uint8_t opcode = 0x69;
    EncRow& row = gpr_row(sub, cfg.prefix, &opcode, 1, cfg.expect_rex_w,
                          RexBit::R_rd | RexBit::B_rs1);
    row.has_modrm = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::RegReg);
    row.imm_size = cfg.imm_width;

    sub.probes.reserve(5);
    for (const auto& p : probes) {
        sub.probes.push_back({ p.rd_idx, p.rs1_idx, cfg.imm_value, 0, p.bytes });
    }
    (void)rex_off;
    return sub;
}


InferResult infer_imul_ri_3op(const char* mnemonic) {
    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    r.subs.push_back(placeholder_cell());

    const InferImulRIConfig cfgs[] = {
        { 2, "ax", "dx", "r9w", "cx", "dx", "r9w", 0x100, 2, 0x66, false },
        { 4, "eax","edx","r9d", "ecx","edx","r9d", 0x100, 4, 0,    false },
        { 8, "rax","rdx","r9",  "rcx","rdx","r9",  0x100, 4, 0,    true  },
    };
    for (const auto& cfg : cfgs) {
        std::string err;
        SubInfer sub = infer_imul_ri_at_size(mnemonic, cfg, err);
        if (!err.empty()) return fail(err);
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// ============================================================================
// SHIFT_BY_SIZE_IMM : `<mn> rd, imm8` -- shift / rotate by literal count
// ============================================================================


struct InferShiftImmConfig {
    uint8_t size;
    const char* rcx_n;  const char* rdx_n;  const char* r9_n;
    uint8_t prefix;
    bool    expect_rex_w;
};

static SubInfer infer_shift_imm_at_size(const char* mnemonic,
                                        const InferShiftImmConfig& cfg,
                                        std::string& error) {
    SubInfer sub{};
    sub.size = cfg.size;
    int64_t imm_value = 5;   // any small count works (and won't be folded)

    struct Probe {
        const char* rd; int rd_idx; std::vector<uint8_t> bytes;
    };
    Probe probes[] = {
        { cfg.rcx_n, 1, {} },
        { cfg.rdx_n, 2, {} },
        { cfg.r9_n,  9, {} },
    };
    char snippet[256];
    for (auto& p : probes) {
        std::snprintf(snippet, sizeof(snippet),
            "%s %s, %lld", mnemonic, p.rd,
            static_cast<long long>(imm_value));
        if (!fasm_assemble(snippet, p.bytes, error)) return sub;
    }
    const std::vector<uint8_t>& B0 = probes[0].bytes;

    size_t cur = 0;
    if (cfg.prefix != 0) {
        if (B0[cur] != cfg.prefix) {
            set_error(error, "`%s` SHIFT_IMM size=%u: prefix mismatch", mnemonic, cfg.size);
            return sub;
        }
        ++cur;
    }
    bool has_rex = (B0[cur] & 0xF0) == 0x40;
    size_t rex_off = cur;
    if (has_rex) ++cur;

    // Layout: <opcode> <ModR/M> <imm8>.
    if (B0.size() < cur + 1 + 1 + 1) {
        error = std::string("`") + mnemonic + "` SHIFT_IMM: too short";
        return sub;
    }
    size_t imm_off    = B0.size() - 1;
    size_t modrm_off  = imm_off - 1;
    size_t opcode_off = cur;
    if (modrm_off != opcode_off + 1) {
        error = std::string("`") + mnemonic + "` SHIFT_IMM: opcode not 1 byte";
        return sub;
    }
    if (B0[imm_off] != static_cast<uint8_t>(imm_value)) {
        set_error(error, "`%s` SHIFT_IMM size=%u: imm byte = 0x%02X, expected 0x%02X",
            mnemonic, cfg.size, B0[imm_off],
            static_cast<unsigned>(imm_value & 0xFF));
        return sub;
    }

    // ModR/M : mod=11, reg = /digit, rm = rd low3.
    uint8_t mr0 = B0[modrm_off];
    if ((mr0 >> 6) != 0b11) {
        error = std::string("`") + mnemonic + "` SHIFT_IMM: ModR/M mod != 11";
        return sub;
    }
    uint8_t digit = (mr0 >> 3) & 7;
    uint8_t rm    = mr0 & 7;
    if (rm != 1) {
        error = std::string("`") + mnemonic + "` SHIFT_IMM: baseline rm != rcx";
        return sub;
    }
    // rdx probe : rm should become 2.
    if ((probes[1].bytes[modrm_off] & 7) != 2) {
        error = std::string("`") + mnemonic + "` SHIFT_IMM: rdx rm != 2";
        return sub;
    }

    // B0[opcode_off] is 0xC0 (size=1) or 0xC1 (others).
    EncRow& row = gpr_row(sub, cfg.prefix, &B0[opcode_off], 1, cfg.expect_rex_w, RexBit::B_rd);
    row.has_modrm = true;
    row.modrm_rule = ModRm::make_with_ext(ModRm::Mod::RegReg, digit) |
                     ModRm::kRegFromRs1;
    row.imm_size = 1;

    sub.probes.reserve(3);
    for (const auto& p : probes) {
        sub.probes.push_back({ p.rd_idx, 0, imm_value, 0, p.bytes });
    }
    (void)rex_off;
    return sub;
}


InferResult infer_shift_by_size_imm(const char* mnemonic) {
    const InferShiftImmConfig cfgs[] = {
        { 1, "cl",  "dl",  "r9b", 0,    false },
        { 2, "cx",  "dx",  "r9w", 0x66, false },
        { 4, "ecx", "edx", "r9d", 0,    false },
        { 8, "rcx", "rdx", "r9",  0,    true  },
    };
    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (const auto& cfg : cfgs) {
        std::string err;
        SubInfer sub = infer_shift_imm_at_size(mnemonic, cfg, err);
        if (!err.empty()) return fail(err);
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// ============================================================================
// SSE packed memory load/store (PD = 0x66 prefix, PS = no prefix)
// ============================================================================

// Forward decl : defined later (static linkage).
static InferResult infer_sse_mem_impl(const char* mnemonic,
                                      uint8_t prefix,
                                      bool is_store);

InferResult infer_sse_pd_mem_load(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0x66, /*is_store=*/false);
}
InferResult infer_sse_pd_mem_store(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0x66, /*is_store=*/true);
}
InferResult infer_sse_np_mem_load(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0, /*is_store=*/false);   // no mandatory prefix
}
InferResult infer_sse_np_mem_store(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0, /*is_store=*/true);
}

// ============================================================================
// MOVX_RR : sign / zero extension, 6 sub-rows in BY_SIZE_SIGNED order
// ============================================================================
//
// Sub-row indices (matches the dispatcher's
// `pool_index + src_log2*2 + (is_signed ? 1 : 0)` lookup) :
//   0 : (src=1, unsigned) -> movzx r64, r/m8
//   1 : (src=1, signed)   -> movsx r64, r/m8
//   2 : (src=2, unsigned) -> movzx r64, r/m16
//   3 : (src=2, signed)   -> movsx r64, r/m16
//   4 : (src=4, unsigned) -> mov r32, r/m32 (implicit zero-ext to r64)
//   5 : (src=4, signed)   -> movsxd r64, r/m32


struct InferMovxSub {
    const char* mnemonic;       // "movzx" / "movsx" / "mov" / "movsxd"
    const char* dst_b; const char* dst_l; const char* dst_h;
    const char* src_b; const char* src_l; const char* src_h;
    bool        expect_rex_w;    // size=4 unsigned uses r32 destination, no REX.W
    bool        swap_operands;   // FASM picks `r/m, reg` (swap) for plain `mov r32, r32`
};

static SubInfer movx_run(const InferMovxSub& sub_cfg, std::string& err) {
    const MixedRRRegs rd  = { sub_cfg.dst_b, sub_cfg.dst_l, sub_cfg.dst_h, 0, 2, 9 };
    const MixedRRRegs rs1 = { sub_cfg.src_b, sub_cfg.src_l, sub_cfg.src_h, 1, 2, 9 };
    InferResult r = infer_mixed_rr(mixed_rr_config(sub_cfg.mnemonic, 0, sub_cfg.expect_rex_w,
                                                   rd, rs1, sub_cfg.swap_operands));
    if (!r.ok) { err = r.error; return {}; }
    return std::move(r.subs[0]);
}


InferResult infer_movx_rr_signed(const char* /*mnemonic*/) {
    // Each sub-row has its own FASM mnemonic; ignore the table's
    // fasm_mnemonic. (kInstrTable["MOVX_RR"].fasm_mnemonic is just a
    // tag for diagnostics.)
    InferResult r;
    r.ok = true;
    r.subs.reserve(6);

    const InferMovxSub subs[] = {
        // (src=1, unsigned) : movzx r64, r8  -- REX.W needed for 64-bit dst.
        { "movzx",  "rax", "rdx", "r9",  "cl",  "dl",  "r9b", /*W=*/true,  /*swap=*/false },
        // (src=1, signed)   : movsx r64, r8
        { "movsx",  "rax", "rdx", "r9",  "cl",  "dl",  "r9b", /*W=*/true,  /*swap=*/false },
        // (src=2, unsigned) : movzx r64, r16
        { "movzx",  "rax", "rdx", "r9",  "cx",  "dx",  "r9w", /*W=*/true,  /*swap=*/false },
        // (src=2, signed)   : movsx r64, r16
        { "movsx",  "rax", "rdx", "r9",  "cx",  "dx",  "r9w", /*W=*/true,  /*swap=*/false },
        // (src=4, unsigned) : mov r32, r32 -- FASM picks the `r/m, reg`
        // form (opcode 0x89) over `r, r/m` (0x8B) ; both encode the
        // same operation. Tell the inference that's the swapped form so
        // the EncRow gets kRegFromRs1 and REX bits are mapped right.
        { "mov",    "eax", "edx", "r9d", "ecx", "edx", "r9d", /*W=*/false, /*swap=*/true  },
        // (src=4, signed)   : movsxd r64, r32
        { "movsxd", "rax", "rdx", "r9",  "ecx", "edx", "r9d", /*W=*/true,  /*swap=*/false },
    };
    for (const auto& s : subs) {
        std::string err;
        SubInfer sub = movx_run(s, err);
        if (!err.empty()) return fail(err);
        sub.size = 0;   // not meaningful for BY_SIZE_SIGNED sub-rows
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// ============================================================================
// AVX inference (VEX-encoded)
// ============================================================================
//
// Generic strategy : probe FASM with low ymm registers (no REX
// extension needed -> FASM emits 2-byte VEX). Decode the VEX bytes
// to derive opcode + L + pp; we always set vex_info bits without
// reading W (we only handle W=0 / 128-or-256 forms for now). The
// dispatcher emits 2-byte or 3-byte VEX based on the operand
// register values at codegen time.


// Decode the pp field of a VEX byte (bits 1:0 of byte_1 in both
// 2-byte and 3-byte VEX). Returns the Vex::kPpXX constant.
static uint8_t pp_to_vex_const(uint8_t pp) {
    switch (pp & 0x03) {
        case 0: return Vex::kPpNone;
        case 1: return Vex::kPp66;
        case 2: return Vex::kPpF3;
        case 3: return Vex::kPpF2;
    }
    return Vex::kPpNone;
}

// Common decoder. Splits prefix/opcode/ModR/M out of a VEX-encoded
// FASM probe and returns (vex_info, opcode_byte). modrm_off and
// payload_off are returned via output params.
//
// Verifies VEX byte structure: 2-byte (C5) or 3-byte (C4) form with
// mmmmm=1 (0x0F escape).
struct VexParsed {
    uint16_t vex_info;      // L, pp, W, mmmmm, plus is_vex (16 bits:
                            // kVvvvFromRs2 needs a bit beyond a byte).
    uint8_t  opcode_byte;
    size_t   modrm_off;
    size_t   payload_off;   // first byte past ModR/M
    uint8_t  vvvv_inverted; // raw vvvv field from VEX
    uint8_t  rm_modrm;      // ModR/M.rm low3
    uint8_t  reg_modrm;     // ModR/M.reg low3
};

static bool parse_vex(const std::vector<uint8_t>& B, std::string& error,
                      const char* mn, VexParsed& out) {
    out = VexParsed{};
    if (B.size() < 4) {
        error = std::string("`") + mn + "` VEX probe too short";
        return false;
    }
    size_t cur = 0;
    uint8_t L_bit  = 0;
    uint8_t W_bit  = 0;
    uint8_t pp     = 0;
    uint8_t mmmmm  = 1;  // 2-byte VEX implies mmmmm = 1 (0F escape)
    if (B[0] == 0xC5) {
        if (B.size() < 4) { error = std::string("`") + mn + "` VEX 2-byte too short"; return false; }
        uint8_t b1 = B[1];
        L_bit = (b1 >> 2) & 0x01;
        pp    =  b1       & 0x03;
        out.vvvv_inverted = (b1 >> 3) & 0x0F;
        cur = 2;
    } else if (B[0] == 0xC4) {
        if (B.size() < 5) { error = std::string("`") + mn + "` VEX 3-byte too short"; return false; }
        uint8_t b1 = B[1];
        uint8_t b2 = B[2];
        mmmmm = b1 & 0x1F;
        // Accept mmmmm = 1 (0F), 2 (0F38),
        // or 3 (0F3A). 0F38 is the BMI / SSE4 / many AVX integer family ;
        // 0F3A is BMI RORX / PALIGNR-VEX / VPBLEND / VINSERT. Other values
        // are reserved by Intel and shouldn't be emitted by FASM for any
        // op Phorm surfaces ; reject anything else as a probable encoder /
        // FASM bug rather than silently passing through.
        if (mmmmm != 0x01 && mmmmm != 0x02 && mmmmm != 0x03) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "`%s`: VEX mmmmm=%u, expected 1 (0F) / 2 (0F38) / 3 (0F3A)",
                mn, mmmmm);
            error = buf;
            return false;
        }
        W_bit = (b2 >> 7) & 0x01;
        L_bit = (b2 >> 2) & 0x01;
        pp    =  b2       & 0x03;
        out.vvvv_inverted = (b2 >> 3) & 0x0F;
        cur = 3;
    } else {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
            "`%s`: byte 0 = 0x%02X, expected VEX prefix 0xC4 or 0xC5",
            mn, B[0]);
        error = buf;
        return false;
    }
    // Next byte is the opcode.
    out.opcode_byte = B[cur];
    ++cur;
    out.modrm_off   = cur;
    out.payload_off = cur + 1;
    uint8_t mr = B[cur];
    out.rm_modrm  = mr & 0x07;
    out.reg_modrm = (mr >> 3) & 0x07;
    uint8_t mmmmm_field = static_cast<uint8_t>(mmmmm - 1);  // 1->0, 2->1, 3->2
    out.vex_info = Vex::kIsVex
                 | pp_to_vex_const(pp)
                 | (L_bit ? Vex::kL : 0)
                 | (W_bit ? Vex::kW : 0)
                 | static_cast<uint8_t>(mmmmm_field << Vex::kMmmmmShift);
    return true;
}

// `<mnemonic> <operands>` assembled into `bytes` and its VEX prefix parsed into `vp`; false
// with the reason in `err`.
static bool probe_vex(const char* mnemonic, const std::string& operands,
                      std::vector<uint8_t>& bytes, VexParsed& vp, std::string& err) {
    return fasm_assemble(std::string(mnemonic) + " " + operands, bytes, err) &&
           parse_vex(bytes, err, mnemonic, vp);
}

// A new row for a VEX form: the one opcode byte after the VEX prefix and a ModR/M built by
// `modrm_rule`. The caller sets vex_info (and anything else the form adds).
static EncRow& vex_row(SubInfer& sub, const VexParsed& vp, Predicate predicate,
                       uint8_t modrm_rule) {
    EncRow& row = add_row(sub, predicate);
    row.opcode[0]  = vp.opcode_byte;
    row.opcode_len = 1;
    row.has_modrm  = true;
    row.modrm_rule = modrm_rule;
    return row;
}

// Whether the probe's VEX.W is the GPR operand's width (set for a 64-bit `r64` operand);
// false with the failed result in `r`.
static bool vex_w_matches(const char* mnemonic, const VexParsed& vp, bool r64, InferResult& r) {
    if (r64 == ((vp.vex_info & Vex::kW) != 0)) return true;
    r = failf("`%s` AVX : VEX.W does not match the GPR width", mnemonic);
    return false;
}

// A VEX memory row probed in displacement form `form`.
static EncRow& vex_mem_row(SubInfer& sub, const VexParsed& vp, const DispForm& form,
                           uint8_t modrm_rule) {
    EncRow& row = vex_row(sub, vp, form.predicate, modrm_rule);
    row.disp_size = form.dispBytes;
    return row;
}

// What a per-form check returns when the form passed.
static InferResult form_ok() {
    InferResult r;
    r.ok = true;
    return r;
}

// A VEX memory kind's cell: one FASM-probed variant per displacement form (kDispForms).
// For each, `<mnemonic> operands(form)` is assembled and its VEX prefix parsed, then
// `each(sub, vi, form, bytes, vp)` checks the encoding and adds the form's row and probe,
// returning the failure or form_ok().
template <typename Operands, typename Each>
static InferResult infer_vex_mem_forms(const char* mnemonic, Operands operands, Each each) {
    SubInfer sub{};
    for (uint8_t vi = 0; vi < 3; ++vi) {
        const DispForm& form = kDispForms[vi];
        std::vector<uint8_t> bytes;
        std::string err;
        VexParsed vp;
        if (!probe_vex(mnemonic, operands(form), bytes, vp, err)) return fail(err);
        InferResult r = each(sub, vi, form, bytes, vp);
        if (!r.ok) return r;
    }
    return one_cell(std::move(sub));
}

// ----- 2-operand AVX RR ----------------------------------------------------
//
// One probe, `<mn> <operands>` with the destination register 1 and the source 0, recovers
// the opcode and the VEX bits. No vvvv source (2-op form); REX / prefix unused (VEX path).
// The register WIDTHS in `operands` are what differ between the forms below, and the L bit
// they select is read back from the VEX prefix.
static InferResult infer_avx_2op_probe(const char* mnemonic, const char* operands) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, operands, bytes, vp, err)) return fail(err);

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info;

    sub.probes.reserve(1);
    sub.probes.push_back({ 1, 0, 0, 0, bytes });

    return one_cell(std::move(sub));
}

InferResult infer_avx_2op_rr(const char* mnemonic) {
    return infer_avx_2op_probe(mnemonic, "ymm1, ymm0");
}

// ----- AVX 2-op RR at XMM (L=0) width --------------------------------------
//
// Same shape as infer_avx_2op_rr but probes `<mn> xmm1, xmm0` so the
// VEX L bit lands at 0. VCVTDQ2PS scalar : the YMM
// variant shares the same 0F 5B opcode ; the L bit
// discriminates 8x vs 4x lane count.
InferResult infer_avx_2op_rr_xmm(const char* mnemonic) {
    return infer_avx_2op_probe(mnemonic, "xmm1, xmm0");
}

// ----- AVX/AVX2 broadcast RR (ymm dest + xmm source) -----------------------
//
// VBROADCASTSS / VBROADCASTSD register-source form. The dest is a YMM
// (256-bit) whose lanes get the source's low scalar splat ; the source
// is an XMM. Distinct probe from infer_avx_2op_rr (which uses ymm+ymm)
// because FASM rejects `vbroadcastss ymm1, ymm0` -- the source width
// is fixed at 128 (XMM) by the instruction's spec.

InferResult infer_avx_broadcast_rr(const char* mnemonic) {
    return infer_avx_2op_probe(mnemonic, "ymm1, xmm0");
}

// ----- AVX2 VPMOVMSKB (ymm form) ------------------------------------------
//
// VPMOVMSKB extracts the MSB of each of the 32 bytes in a YMM source
// into bits 0..31 of a GPR dest ; a VEX.256-prefixed variant of the SSE
// PMOVMSKB. Encoding : `C5 FD D7 /r` (no REX.W, VEX.256, 66.0F prefix).
// Dest is a 32-bit GPR at ModR/M.reg (standard non-swapped form) ; source
// is a YMM at ModR/M.rm (mod=11). Probe with `<mn> eax, ymm0`.

InferResult infer_avx_pmovmskb_ymm_r(const char* mnemonic) {
    // Probe rd=1 (ecx) to match the self-check baseline. rd=0 (eax)
    // encodes ModR/M.reg=0 which the self-check would mis-verify.
    return infer_avx_2op_probe(mnemonic, "ecx, ymm0");
}

// ----- AVX 2-op asymmetric xmm-dest / ymm-source -------------------------
//
// VCVTPD2PS (xmm dst, ymm src). Mirror of infer_avx_broadcast_rr with
// the register widths swapped. VEX.L=1 is still set (256-bit operation
// width) but the destination register only writes 128 bits.

InferResult infer_avx_2op_asym_xmm_ymm(const char* mnemonic) {
    return infer_avx_2op_probe(mnemonic, "xmm1, ymm0");
}

// ----- AVX scalar 3-op RR (xmm dst + xmm src1 + xmm src2) ------------------
//
// VSQRTSS_RR / VSQRTSD_RR (and future VADDSS/VMULSS/... scalar AVX
// forms). Probes `<mn> xmm1, xmm3, xmm0` so the vvvv field (encoded
// xmm3 = index 3) is distinguishable from "no source". Distinct from
// infer_avx_3op_rr (which uses ymm) because FASM rejects the ymm
// width on scalar VEX SS/SD variants.

// ----- AVX VSIB masked gather --------------------------------------------
//
// VPGATHERDPS / VPGATHERDPD. Probes
//   `<mn> xmm1, dword [rcx + xmm2*4 + 0x10000], xmm3`  (or qword for _DPD)
// FASM emits :
//   VEX (3-byte, mmmmm=0F38, pp=66, W=0/1, vvvv=~3, L=0)
//   opcode (0x92 / 0x93)
//   ModR/M (mod=10 disp32 ; reg=1 xmm1 ; rm=100 SIB-sentinel)
//   SIB    (scale=10 x4 ; index=010 xmm2 ; base=001 rcx)
//   disp32 (0x10000)
// Row wires : kVvvvFromRs1 (rs1 = mask) + kHasSib is NOT set -- the
// encoder's auto-SIB path fires when rs3 != NO_REG on a VEX mem form
// (MemBasePos::Rs2), routing rs3 -> SIB.index and rs2 -> SIB.base.
// That exact wiring matches gather's semantic mapping (mask=vvvv,
// base=rs2, index=rs3) so we get correct bytes without touching the
// encoder core.

// AVX VSIB masked gather. VGATHERDPS / VGATHERDPD (float variants,
// dword indices). Note the mnemonics have NO 'P' prefix -- Intel/FASM
// naming is VGATHERDPS/DPD for the float ops ; VPGATHERDD/DQ is the
// integer variant. FASM's mnemonic table (SOURCE/TABLES.INC) lists
// `vgatherdps` at opcode 92h and `vgatherdpd` at 92h with the W bit
// distinguishing (the qword-index VGATHERQPS/QPD use opcode 93h).
//
// Probe : `<mn> xmm1, [rcx + xmm2*4<disp>], xmm3` -- FASM accepts
// the Intel-style syntax dst, mem, mask. VEX layout : mmmmm=0F38 (2),
// pp=66 (1), vvvv=~xmm3, L=0 xmm / L=1 ymm, W=0 dps / W=1 dpd.
// ModR/M mod per displacement form ; reg=1 xmm1 ; rm=100 SIB-sentinel.
// SIB scale=10 (*4) ; index=010 (xmm2) ; base=001 (rcx). Encoder wires
// vvvv from rs1 (mask), SIB.base from rs2, SIB.index from rs3 via
// the auto-SIB path (kVvvvFromRs1 + MemBasePos::Rs2).
InferResult infer_avx_gather_rm_mem(const char* mnemonic) {
    auto operands = [](const DispForm& form) {
        return std::string("xmm1, [rcx + xmm2*4") + form.suffix + "], xmm3";
    };
    auto each = [&](SubInfer& sub, uint8_t vi, const DispForm& form,
                    const std::vector<uint8_t>& bytes, const VexParsed& vp) -> InferResult {
        if (vp.vvvv_inverted != 0x0C) {
            return failf("`%s` gather : vvvv = 0x%X, expected 0xC (~xmm3)",
                mnemonic, vp.vvvv_inverted);
        }
        const size_t vex_bytes = (bytes[0] == 0xC5) ? 2 : 3;
        // After VEX : opcode + ModR/M + SIB, then the form's displacement.
        if (bytes.size() < vex_bytes + 1 + 1 + 1) {
            return failf("`%s` gather : length %zu too small for VEX+opcode+ModR/M+SIB",
                mnemonic, bytes.size());
        }
        const uint8_t modrm_byte = bytes[vex_bytes + 1];
        const uint8_t reg_bits   = (modrm_byte >> 3) & 0b111;
        const uint8_t rm_bits    = modrm_byte & 0b111;
        const std::string bad = check_vex_mem_disp(bytes, vex_bytes + 1, vex_bytes + 3, form,
                                                   mnemonic);
        if (!bad.empty()) return fail(bad);
        if (reg_bits != 1) {
            return failf("`%s` gather : ModR/M reg=%u, expected 1 (xmm1)", mnemonic, reg_bits);
        }
        if (rm_bits != 0b100) {
            return failf("`%s` gather : ModR/M rm=%u, expected 100 (SIB-sentinel)", mnemonic, rm_bits);
        }
        const uint8_t sib_byte   = bytes[vex_bytes + 2];
        const uint8_t scale_bits = (sib_byte >> 6) & 0b11;
        const uint8_t index_bits = (sib_byte >> 3) & 0b111;
        const uint8_t base_bits  = sib_byte & 0b111;
        if (scale_bits != 0b10) {
            return failf("`%s` gather : SIB scale=%u, expected 10 (*4)", mnemonic, scale_bits);
        }
        if (index_bits != 2) {
            return failf("`%s` gather : SIB index=%u, expected 2 (xmm2)", mnemonic, index_bits);
        }
        if (base_bits != 1) {
            return failf("`%s` gather : SIB base=%u, expected 1 (rcx)", mnemonic, base_bits);
        }

        // NO kHasSib : we want the encoder's auto-SIB path (sib_for_index)
        // to fire, which uses rs3 for SIB.index and rs2 for SIB.base --
        // matching gather's semantic mapping (mask=vvvv, base=rs2, index=rs3).
        EncRow& row = vex_mem_row(sub, vp, form, ModRm::make(form.mod));
        row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;

        ProbeRecord pr;
        pr.rd_idx      = 1;   // xmm1 dst (ModR/M.reg)
        pr.rs1_idx     = 3;   // xmm3 mask (VEX.vvvv)
        pr.rs2_idx     = 1;   // rcx base (SIB.base)
        pr.rs3_idx     = 2;   // xmm2 idx (SIB.index)
        pr.base_pos    = MemBasePos::Rs2;   // semantic slots: base rs2, index rs3
        pr.imm         = 0;
        pr.disp        = form.disp;
        pr.scale       = 4;   // probe uses `xmm2*4` -> SIB scale bits = 10
        pr.fasm_bytes  = bytes;
        pr.variant_idx = vi;
        sub.probes.push_back(pr);
        return form_ok();
    };
    return infer_vex_mem_forms(mnemonic, operands, each);
}

// AVX 3-op RM_MEM, scalar (`vec` = "xmm") or packed 256-bit (`vec` = "ymm", which makes
// FASM emit VEX.L=1 so the learned prefix carries the width). Probe `<mn> v1, v3, [rcx..]`:
// the RR form's routing (rd in ModR/M.reg, rs1 in VEX.vvvv) with the rm field encoding
// memory; rs2 (mem base) canonicalises to rs1 in the encoder per MemBasePos::Rs2. One
// variant per displacement form. `what` names the family in diagnostics. `imm8`: the form
// takes a trailing imm8 (VINSERTF128), probed as 0 and checked after the displacement.
InferResult infer_avx_3op_rm_mem(const char* mnemonic, const char* vec, const char* what, bool imm8) {
    auto operands = [&](const DispForm& form) {
        return std::string(vec) + "1, " + vec + "3, [rcx" + form.suffix + "]" + (imm8 ? ", 0" : "");
    };
    auto each = [&](SubInfer& sub, uint8_t vi, const DispForm& form,
                    const std::vector<uint8_t>& bytes, const VexParsed& vp) -> InferResult {
        // Verify vvvv encodes <vec>3 (~3 = 0xC).
        if (vp.vvvv_inverted != 0x0C) {
            return failf("`%s` AVX %s 3-op RM_MEM : vvvv = 0x%X, expected 0xC (~%s3)",
                mnemonic, what, vp.vvvv_inverted, vec);
        }
        // ModR/M after VEX + opcode: reg=<vec>1 (001), rm=rcx (001), mod / disp per form.
        const size_t vex_bytes = (bytes[0] == 0xC5) ? 2 : 3;
        if (bytes.size() < vex_bytes + 1 + 1) {
            return failf("`%s` AVX %s 3-op RM_MEM : length %zu too small for VEX+opcode+ModR/M",
                mnemonic, what, bytes.size());
        }
        const size_t  modrm_off  = vex_bytes + 1;
        const uint8_t modrm_byte = bytes[modrm_off];
        const uint8_t reg_bits   = (modrm_byte >> 3) & 0b111;
        const uint8_t rm_bits    = modrm_byte & 0b111;
        if (reg_bits != 1) {
            return failf("`%s` AVX %s 3-op RM_MEM : ModR/M reg=%u, expected 1 (%s1)",
                mnemonic, what, reg_bits, vec);
        }
        if (rm_bits != 1) {
            return failf("`%s` AVX %s 3-op RM_MEM : ModR/M rm=%u, expected 1 (rcx)",
                mnemonic, what, rm_bits);
        }
        const std::string bad = check_vex_mem_disp(bytes, modrm_off, modrm_off + 1, form,
                                                   mnemonic);
        if (!bad.empty()) return fail(bad);
        const size_t imm_off = modrm_off + 1 + form.dispBytes;
        if (imm8 && (bytes.size() != imm_off + 1 || bytes[imm_off] != 0x00)) {
            return failf("`%s` AVX %s 3-op RM_MEM : no trailing imm8 0x00 after the displacement",
                mnemonic, what);
        }

        EncRow& row = vex_mem_row(sub, vp, form, ModRm::make(form.mod));
        row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;
        if (imm8) row.imm_size = 1;

        ProbeRecord pr;
        pr.rd_idx      = 1;   // <vec>1 (dst) -- ModR/M.reg
        pr.rs1_idx     = 3;   // <vec>3 (VEX.vvvv)
        pr.rs2_idx     = 1;   // rcx (mem base) -- will be canonicalised to rs1 by encoder
        pr.base_pos    = MemBasePos::Rs2;   // semantic slots (VEX row: no shift applied)
        pr.imm         = 0;
        pr.disp        = form.disp;
        pr.fasm_bytes  = bytes;
        pr.variant_idx = vi;
        sub.probes.push_back(pr);
        return form_ok();
    };
    return infer_vex_mem_forms(mnemonic, operands, each);
}

InferResult infer_avx_scalar_3op_rr(const char* mnemonic) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "xmm1, xmm3, xmm0", bytes, vp, err)) return fail(err);

    // Verify vvvv encodes xmm3 (~3 = 0b1100 = 0xC) so the emitter's
    // kVvvvFromRs1 routing lands on the correct source.
    if (vp.vvvv_inverted != 0x0C) {
        return failf("`%s` AVX scalar 3-op : vvvv = 0x%X, expected 0xC (~xmm3)",
            mnemonic, vp.vvvv_inverted);
    }
    if (vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX scalar 3-op : ModR/M reg=%u rm=%u, expected 1/0",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;

    sub.probes.reserve(1);
    ProbeRecord pr;
    pr.rd_idx     = 1;   // xmm1
    pr.rs1_idx    = 3;   // xmm3 (vvvv)
    pr.imm        = 0;
    pr.disp       = 0;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);

    return one_cell(std::move(sub));
}

// ----- AVX 2-op RR with imm8 (`<mn> ymm, ymm, imm8`) -----------------------
//
// VROUNDPS / VROUNDPD -- 2 register operands + imm8 mode selector.
// Encoded as VEX + 0F3A escape + opcode byte + ModR/M + imm8. FASM
// probe : `<mn> ymm1, ymm0, 0`. Distinct from PSHUFD_RI (which uses
// xmm width + legacy prefix path).

InferResult infer_avx_2op_rri(const char* mnemonic) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "ymm1, ymm0, 0", bytes, vp, err)) return fail(err);

    // Verify ModR/M reg=ymm1=001 rm=ymm0=000, then the trailing imm8.
    if (vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX 2-op RRI : ModR/M reg=%u rm=%u, expected 1/0",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }
    if (bytes.size() < vp.payload_off + 1) {
        return failf("`%s` AVX 2-op RRI : too short for trailing imm8 (payload=%zu size=%zu)",
            mnemonic, vp.payload_off, bytes.size());
    }
    if (bytes[vp.payload_off] != 0x00) {
        return failf("`%s` AVX 2-op RRI : imm8 = 0x%02X, expected 0x00",
            mnemonic, bytes[vp.payload_off]);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.imm_size   = 1;   // one trailing imm8 byte
    row.vex_info   = vp.vex_info;

    sub.probes.reserve(1);
    ProbeRecord pr;
    pr.rd_idx     = 1;
    pr.rs1_idx    = 0;
    pr.imm        = 0;
    pr.disp       = 0;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);

    return one_cell(std::move(sub));
}

// ----- AVX GPR -> XMM move (`<mn> xmm, r32|r64`) ---------------------------
//
// VMOVD / VMOVQ (VEX.128.66.0F.W0|W1 6E): the XMM destination (rd) in
// ModR/M.reg, the GPR source (rs1) in rm, no vvvv. W comes from the probe
// (the 64-bit spelling sets it), so the row's vex_info carries it.

InferResult infer_avx_xmm_from_gpr(const char* mnemonic) {
    SubInfer sub{};

    const bool q = is_movq(mnemonic, 4);
    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, q ? "xmm1, rax" : "xmm1, eax", bytes, vp, err)) return fail(err);
    if (vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX xmm-from-gpr : ModR/M reg=%u rm=%u, expected 1/0",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, q, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    // 128 bits only: VEX.L=1 is #UD. An instruction carrying a vector width is refused rather
    // than encoded with L=1 (its size is otherwise the GPR's width, which never reads this).
    row.vex_info   = static_cast<uint16_t>(vp.vex_info | Vex::kNo256);

    sub.probes.reserve(1);
    sub.probes.push_back({ 1, 0, 0, 0, bytes });

    return one_cell(std::move(sub));
}

// ----- AVX XMM -> GPR move (`<mn> r32|r64, xmm`) ---------------------------
//
// VMOVD / VMOVQ (VEX.128.66.0F.W0|W1 7E): the XMM source (rs1) in ModR/M.reg,
// the GPR destination (rd) in rm, no vvvv -- the swapped map, as VEXTRACTF128's.
// W comes from the probe (the 64-bit spelling sets it).

InferResult infer_avx_gpr_from_xmm(const char* mnemonic) {
    SubInfer sub{};

    const bool q = is_movq(mnemonic, 4);
    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, q ? "rax, xmm1" : "eax, xmm1", bytes, vp, err)) return fail(err);
    if (vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX gpr-from-xmm : ModR/M reg=%u rm=%u, expected 1 (source) / 0 (dest)",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, q, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make_swapped(ModRm::Mod::RegReg));
    // 128 bits only, as infer_avx_xmm_from_gpr's row.
    row.vex_info   = static_cast<uint16_t>(vp.vex_info | Vex::kNo256);

    sub.probes.reserve(1);
    sub.probes.push_back({ 0, 1, 0, 0, bytes });

    return one_cell(std::move(sub));
}

// ----- Opmask moves (`kmovq k, r64` / `kmovq r64, k` / `kmovq k, k`) -------
//
// KMOVQ (VEX.L0.F2.0F.W1 92 / 93, VEX.L0.0F.W1 90): rd in ModR/M.reg, rs1 in rm, no vvvv,
// W1. `operands` names rd's register `rdIdx` and rs1's `rs1Idx` (k1, rax, k2: 1, 0, 2).

InferResult infer_kmov_rr(const char* mnemonic, const char* operands, int rdIdx, int rs1Idx, bool w1) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, operands, bytes, vp, err)) return fail(err);
    if (vp.reg_modrm != rdIdx || vp.rm_modrm != rs1Idx) {
        return failf("`%s %s` : ModR/M reg=%u rm=%u, expected %d (rd) / %d (rs1)", mnemonic, operands,
            static_cast<unsigned>(vp.reg_modrm), static_cast<unsigned>(vp.rm_modrm), rdIdx, rs1Idx);
    }
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, w1, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info;

    sub.probes.reserve(1);
    sub.probes.push_back({ rdIdx, rs1Idx, 0, 0, bytes });

    return one_cell(std::move(sub));
}

// KSHIFTRQ / KSHIFTLQ (VEX.L0.66.0F3A.W1 31 / 33): KMOVQ k, k's routing and a trailing imm8.
// Probe: `<mn> k1, k2, 5`.
InferResult infer_kmask_rri(const char* mnemonic) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "k1, k2, 5", bytes, vp, err)) return fail(err);
    if (vp.reg_modrm != 1 || vp.rm_modrm != 2)
        return failf("`%s k1, k2, 5` : ModR/M reg=%u rm=%u, expected 1 (rd) / 2 (rs1)", mnemonic,
                     static_cast<unsigned>(vp.reg_modrm), static_cast<unsigned>(vp.rm_modrm));
    if (bytes.size() != vp.payload_off + 1 || bytes[vp.payload_off] != 0x05)
        return failf("`%s k1, k2, 5` : no trailing imm8 0x05 (payload at %zu of %zu bytes)", mnemonic,
                     vp.payload_off, bytes.size());
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, true, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.imm_size = 1;
    row.vex_info = vp.vex_info;

    sub.probes.reserve(1);
    sub.probes.push_back({ 1, 2, 5, 0, bytes });

    return one_cell(std::move(sub));
}

// The mask logic `<mn> k1, k2, k3` (KANDQ ..., VEX.L1.0F.W1): rd in reg, rs1 in vvvv, rs2 in rm.
InferResult infer_kmask_3op(const char* mnemonic) {
    SubInfer sub{};
    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "k1, k2, k3", bytes, vp, err)) return fail(err);
    const unsigned vvvv = (~vp.vvvv_inverted) & 0x0F;
    if (vp.reg_modrm != 1 || vvvv != 2 || vp.rm_modrm != 3)
        return failf("`%s k1, k2, k3` : reg=%u vvvv=%u rm=%u, expected 1 / 2 / 3", mnemonic,
                     static_cast<unsigned>(vp.reg_modrm), vvvv, static_cast<unsigned>(vp.rm_modrm));
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, true, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;

    ProbeRecord pr{};
    pr.rd_idx  = 1;
    pr.rs1_idx = 2;
    pr.rs2_idx = 3;
    pr.rs3_idx = -1;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);
    return one_cell(std::move(sub));
}

// ----- AVX scalar converts (`<mn> xmm, xmm, r` / `<mn> r, xmm`) ------------
//
// VCVTSI2SD / VCVTSI2SS (VEX.F2|F3.0F 2A): AVX_SCALAR_3OP_RR's map (rd in reg, rs1
// in vvvv, rs2 in rm) with a GPR in rm. VCVT(T)SD2SI / VCVT(T)SS2SI (2C / 2D): the
// GPR rd in reg, the xmm rs1 in rm, no vvvv. VEX.W is the GPR's width: `r64` probes
// rax and expects W1, else eax and W0.

InferResult infer_avx_cvt_to_fp(const char* mnemonic, bool r64) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, r64 ? "xmm1, xmm3, rax" : "xmm1, xmm3, eax", bytes, vp, err)) {
        return fail(err);
    }
    if (vp.vvvv_inverted != 0x0C || vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX convert to fp : vvvv=0x%X reg=%u rm=%u, expected 0xC (~xmm3) / 1 / 0",
            mnemonic, vp.vvvv_inverted, vp.reg_modrm, vp.rm_modrm);
    }
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, r64, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;

    ProbeRecord pr;
    pr.rd_idx     = 1;   // xmm1
    pr.rs1_idx    = 3;   // xmm3 (vvvv)
    pr.rs2_idx    = 0;   // rax / eax (rm)
    pr.imm        = 0;
    pr.disp       = 0;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);

    return one_cell(std::move(sub));
}

InferResult infer_avx_cvt_from_fp(const char* mnemonic, bool r64) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, r64 ? "rax, xmm1" : "eax, xmm1", bytes, vp, err)) return fail(err);
    if (vp.vvvv_inverted != 0x0F || vp.reg_modrm != 0 || vp.rm_modrm != 1) {
        return failf("`%s` AVX convert from fp : vvvv=0x%X reg=%u rm=%u, expected 0xF (none) / 0 / 1",
            mnemonic, vp.vvvv_inverted, vp.reg_modrm, vp.rm_modrm);
    }
    InferResult wrong;
    if (!vex_w_matches(mnemonic, vp, r64, wrong)) return wrong;

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info;

    sub.probes.reserve(1);
    sub.probes.push_back({ 0, 1, 0, 0, bytes });

    return one_cell(std::move(sub));
}

// ----- AVX 3-op RR with imm8 (`<mn> ymm, ymm, ymm, imm8`) ------------------
//
// VSHUFPS: AVX_3OP_RR's operand map (rd in reg, rs1 in vvvv, rs2 in rm) plus a
// trailing imm8.

InferResult infer_avx_3op_rri(const char* mnemonic, const char* width, const char* rmWidth) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    const std::string w(width), rm(rmWidth);
    VexParsed vp;
    if (!probe_vex(mnemonic, w + "1, " + w + "3, " + rm + "0, 0", bytes, vp, err)) return fail(err);
    if (vp.vvvv_inverted != 0x0C || vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX 3-op RRI : vvvv=0x%X reg=%u rm=%u, expected 0xC/1/0",
            mnemonic, vp.vvvv_inverted, vp.reg_modrm, vp.rm_modrm);
    }
    if (bytes.size() < vp.payload_off + 1 || bytes[vp.payload_off] != 0x00) {
        return failf("`%s` AVX 3-op RRI : no trailing imm8 0x00", mnemonic);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.imm_size   = 1;
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;

    sub.probes.reserve(1);
    ProbeRecord pr;
    pr.rd_idx     = 1;
    pr.rs1_idx    = 3;
    pr.rs2_idx    = 0;
    pr.imm        = 0;
    pr.disp       = 0;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);

    return one_cell(std::move(sub));
}

// ----- AVX extract (`<mn> xmm, ymm, imm8` / `<mn> r64, xmm, imm8`) -----------
//
// VEXTRACTF128 (VEX.256.66.0F3A 19 /r ib) and VPEXTRQ (VEX.128.66.0F3A.W1 16 /r
// ib): the SOURCE (rs1) in ModR/M.reg and the DESTINATION (rd) in rm -- the
// r/m,reg direction, so kRegFromRs1. `operands` probes with distinct registers
// (register 0 the destination, 1 the source) so the check can tell the two slots
// apart; the widths in it select VEX.L, and a GPR destination's VEX.W.

InferResult infer_avx_extract_rri(const char* mnemonic, const char* operands) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, operands, bytes, vp, err)) return fail(err);
    if (vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX extract : ModR/M reg=%u rm=%u, expected 1 (source) / 0 (dest)",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }
    if (bytes.size() < vp.payload_off + 1 || bytes[vp.payload_off] != 0x00) {
        return failf("`%s` AVX extract : no trailing imm8 0x00", mnemonic);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make_swapped(ModRm::Mod::RegReg));
    row.imm_size   = 1;
    row.vex_info   = vp.vex_info;

    sub.probes.reserve(1);
    sub.probes.push_back({ 0, 1, 0, 0, bytes });

    return one_cell(std::move(sub));
}

// ----- AVX 4-op register form via Is4 (`<mn> ymm, ymm, ymm, ymm`) ----------
//
// VBLENDVPS / VBLENDVPD. FASM probe : `<mn> ymm0, ymm1, ymm2, ymm3`
// gives us the opcode + VEX bits + the trailing imm8 byte with
// ymm3's index (3) in the upper nibble (0x30). We set kMaskInImm4
// so the emitter regenerates the imm8 from Phorm's rs3 at every call
// site instead of embedding the probe's fixed value.

InferResult infer_avx_blendv_rr(const char* mnemonic) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "ymm0, ymm1, ymm2, ymm3", bytes, vp, err)) return fail(err);

    // Verify vvvv encodes ymm1 (~1 = 0xE).
    if (vp.vvvv_inverted != 0x0E) {
        return failf("`%s` AVX blendv : vvvv = 0x%X, expected 0xE (~ymm1)",
            mnemonic, vp.vvvv_inverted);
    }
    // ModR/M : reg=ymm0=000, rm=ymm2=010.
    if (vp.reg_modrm != 0 || vp.rm_modrm != 2) {
        return failf("`%s` AVX blendv : ModR/M reg=%u rm=%u, expected 0/2",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }
    // Trailing imm8 : upper nibble = ymm3 (3), so imm8 = 0x30.
    if (bytes.size() < vp.payload_off + 1) {
        return failf("`%s` AVX blendv : too short for Is4 byte (payload=%zu size=%zu)",
            mnemonic, vp.payload_off, bytes.size());
    }
    if (bytes[vp.payload_off] != 0x30) {
        return failf("`%s` AVX blendv : Is4 byte = 0x%02X, expected 0x30 (~ymm3<<4)",
            mnemonic, bytes[vp.payload_off]);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.imm_size   = 1;
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1 | Vex::kMaskInImm4;

    sub.probes.reserve(1);
    ProbeRecord pr;
    pr.rd_idx     = 0;   // ymm0
    pr.rs1_idx    = 1;   // ymm1 (vvvv)
    pr.rs2_idx    = 2;   // ymm2 (rm)
    pr.rs3_idx    = 3;   // ymm3 (Is4 upper nibble)
    pr.imm        = 0;   // literal imm ignored ; kMaskInImm4 synthesizes it
    pr.disp       = 0;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);

    return one_cell(std::move(sub));
}

// ----- 3-operand AVX RR ----------------------------------------------------

InferResult infer_avx_3op_rr(const char* mnemonic) {
    SubInfer sub{};

    // Probe `<mn> ymm1, ymm3, ymm0` so the vvvv field's value (encoded
    // ymm3 = index 3) is distinguishable from "no source".
    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "ymm1, ymm3, ymm0", bytes, vp, err)) return fail(err);

    // Verify vvvv encodes ymm3 (~3 = 0b1100 = 0xC).
    if (vp.vvvv_inverted != 0x0C) {
        return failf("`%s` AVX 3-op: vvvv = 0x%X, expected 0xC (~ymm3)",
            mnemonic, vp.vvvv_inverted);
    }
    // Verify ModR/M : reg=ymm1=001, rm=ymm0=000.
    if (vp.reg_modrm != 1 || vp.rm_modrm != 0) {
        return failf("`%s` AVX 3-op: ModR/M reg=%u rm=%u, expected 1/0",
            mnemonic, vp.reg_modrm, vp.rm_modrm);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRs1;

    sub.probes.reserve(1);
    ProbeRecord pr;
    pr.rd_idx  = 1;     // ymm1
    pr.rs1_idx = 3;     // ymm3 (vvvv)
    pr.imm     = 0;
    pr.disp    = 0;
    pr.fasm_bytes = bytes;
    sub.probes.push_back(pr);
    sub.probes.back().disp = 0;     // ymm0 = index 0; harmless

    return one_cell(std::move(sub));
}

// ============================================================================
// EVEX
// ============================================================================
//
// An EVEX probe is `62 P0 P1 P2 opcode ModR/M ...` (Intel SDM vol. 2A, 2.7.1):
//   P0 = ~R ~X ~B ~R' 0 m m m   P1 = W ~vvvv 1 pp   P2 = z L'L b ~V' aaa

// The fields of an EVEX probe.
struct EvexParsed {
    uint16_t evex_info;   // kIsEvex, W, pp, the map
    uint8_t  opcode_byte;
    uint8_t  vvvv;        // the five-bit vvvv register, V' folded in, uninverted
    uint8_t  LL;          // L'L: 0 128, 1 256, 2 512
    uint8_t  zba;         // z, b and aaa, all of which a plain probe leaves zero
    uint8_t  modrm;
};

bool parse_evex(const std::vector<uint8_t>& B, std::string& error, const char* mn, EvexParsed& out) {
    out = EvexParsed{};
    if (B.size() < 6 || B[0] != 0x62) {
        error = std::string("`") + mn + "`: not an EVEX encoding (no 62 prefix)";
        return false;
    }
    const uint8_t p0 = B[1], p1 = B[2], p2 = B[3];
    const uint8_t map = p0 & 0x07;
    if ((p0 & 0x08) != 0 || map < 1 || map > 3 || (p1 & 0x04) == 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "`%s`: malformed EVEX prefix 62 %02X %02X %02X", mn, p0, p1, p2);
        error = buf;
        return false;
    }
    out.evex_info = static_cast<uint16_t>(Evex::kIsEvex | ((p1 & 0x80) ? Evex::kW : 0) |
                                          ((p1 & 0x03) << Evex::kPpShift) | (map << Evex::kMapShift));
    out.vvvv = static_cast<uint8_t>((((~p1) >> 3) & 0x0F) | ((((~p2) >> 3) & 1) << 4));
    out.LL = static_cast<uint8_t>((p2 >> 5) & 0x03);
    out.zba = static_cast<uint8_t>(p2 & 0x97);
    out.opcode_byte = B[4];
    out.modrm = B[5];
    return true;
}

// The vex_info bits that say which register goes where (vvvv, the Is4 imm), as opposed to
// the VEX prefix's own fields: what an EVEX row keeps of its VEX twin.
constexpr uint16_t kVexRoutingBits = Vex::kVvvvFromRs1 | Vex::kVvvvFromRs2 | Vex::kVvvvFromRs3 |
                                     Vex::kVvvvFromRd | Vex::kMaskInImm4;

int evex_k_reg(int reg) { return reg & 7; }

// A GPR slot's register: the probe set's within the sixteen.
static int evex_gpr_reg(int reg) { return reg & 15; }

EvexTemplateSlots evex_template_slots(const char* tmpl) {
    EvexTemplateSlots t;
    for (const char* p = tmpl; *p; ++p)
        if ((*p == 'X' || *p == 'Y' || *p == 'Z' || *p == 'K' || *p == 'Q' || *p == 'D') && p[1]) {
            const int s = p[1] == 'd' ? 0 : p[1] - '0';
            if (s < 0 || s > 3) throw std::logic_error(std::string("evex_template_slots: bad slot in ") + tmpl);
            t.uses[s] = true;
            t.k[s] = *p == 'K';
            t.g[s] = *p == 'Q' || *p == 'D';
        }
    return t;
}

int EvexTemplateSlots::reg(const int regs[4], int s) const {
    return k[s] ? evex_k_reg(regs[s]) : g[s] ? evex_gpr_reg(regs[s]) : regs[s];
}

void evex_fixed128_regs(const EvexTemplateSlots& ts, const int regs[4], int out[4]) {
    for (int s = 0; s < 4; ++s) out[s] = (ts.uses[s] && !ts.k[s] && !ts.g[s]) ? (regs[s] | 16) : regs[s];
}

// A GPR's name at 64 bits (`Q`) or 32 (`D`): x64::gprName's, its 32-bit form derived (RAX ->
// EAX, R9 -> R9D). FASM reads either case.
static std::string evex_gpr_name(int reg, bool d32) {
    const std::string n64 = x64::gprName(static_cast<int8_t>(evex_gpr_reg(reg)));
    if (!d32) return n64;
    return (n64[1] >= '0' && n64[1] <= '9') ? n64 + "D" : "E" + n64.substr(1);
}

std::string evex_reg_operands(const char* tmpl, const int regs[4], int64_t imm, unsigned lengthBytes) {
    std::string out;
    for (const char* p = tmpl; *p; ++p) {
        if (*p == 'Q' || *p == 'D') {   // a GPR: the slot's register within the sixteen
            const char slot = p[1];
            const int idx = slot == 'd' ? 0 : slot - '0';
            if (idx < 0 || idx > 3) throw std::logic_error(std::string("evex_reg_operands: bad slot in ") + tmpl);
            out += evex_gpr_name(regs[idx], *p == 'D');
            ++p;
            continue;
        }
        if (*p == 'X' || *p == 'Y' || *p == 'Z') {
            const char slot = p[1];
            const int idx = slot == 'd' ? 0 : slot - '0';
            if (idx < 0 || idx > 3) throw std::logic_error(std::string("evex_reg_operands: bad slot in ") + tmpl);
            const unsigned bytes = *p == 'Z' ? lengthBytes : *p == 'Y' ? std::max(lengthBytes / 2, 16u) : 16u;
            out += bytes == 64 ? "zmm" : bytes == 32 ? "ymm" : "xmm";
            out += std::to_string(regs[idx]);
            ++p;
        } else if (*p == 'K') {   // a k register: the slot's register within the eight
            const char slot = p[1];
            const int idx = slot == 'd' ? 0 : slot - '0';
            if (idx < 0 || idx > 3) throw std::logic_error(std::string("evex_reg_operands: bad slot in ") + tmpl);
            out += "k" + std::to_string(evex_k_reg(regs[idx]));
            ++p;
        } else if (*p == 'M') {
            out += "[rcx]";
        } else if (*p == '#') {
            out += std::to_string(imm);
        } else {
            out += *p;
        }
    }
    return out;
}

// The FasmKinds that are no packed vector form whose `size` is its length: scalars, lane-width
// shifts, the xmm-only form, GPR forms, the shapes with every length (masked moves, gathers,
// the movemask), and the non-vector kinds. Case labels (with `FK` the FasmKind) for the two
// tables over the kinds that both answer them alike, evexFormOf and vecLengthTemplateOf.
#define PREPHORM_CASES_NOT_A_PACKED_LENGTH_KIND                                                          \
    case FK::UNSUPPORTED: case FK::RR_SINGLE: case FK::RR_BY_SIZE: case FK::RI_BY_SIZE:                  \
    case FK::RI_BY_SIZE_GROUP1: case FK::SHIFT_BY_SIZE: case FK::UNARY_BY_SIZE: case FK::JCC_REL32:      \
    case FK::JMP_REL32: case FK::SETCC: case FK::CALL_REL32: case FK::RET_TRIVIAL: case FK::PUSH_POP_R:  \
    case FK::BSWAP_R64:                                                                                  \
    case FK::CMOVCC_RR: case FK::PSHUFD_RI: case FK::PALIGNR_RI: case FK::SSE_SHIFT_IMM_RI:              \
    case FK::BMI_VEX_3OP_RR: case FK::BMI_VEX_2OP_DIGIT_RR: case FK::PMOVMSKB_R: case FK::INDIRECT_BR_R: \
    case FK::SSE_SD_RR: case FK::SSE_SS_RR: case FK::BMI_RR_F3_64: case FK::XCHG_RR_64:                  \
    case FK::SSE_PD_RR: case FK::SSE_NP_RR: case FK::XMM_FROM_GPR: case FK::GPR_FROM_XMM:                \
    case FK::CVT_TO_FP: case FK::CVT_FROM_FP: case FK::CVT_TO_FP_R32: case FK::CVT_FROM_FP_R32:          \
    case FK::CVT_FP_FP: case FK::MEM_LOAD_BY_SIZE: case FK::MEM_STORE_BY_SIZE: case FK::MEM_LOAD_EXTEND: \
    case FK::MEM_LOAD_BY_SIZE_NO_BYTE: case FK::MEM_STORE_BY_SIZE_NO_BYTE: case FK::MEM_ONLY_FIXED_DIGIT: \
    case FK::MI_BY_SIZE: case FK::MI_BY_SIZE_GROUP1: case FK::SSE_SD_MEM_LOAD: case FK::SSE_SD_MEM_STORE: \
    case FK::SSE_SS_MEM_LOAD: case FK::SSE_SS_MEM_STORE: case FK::SSE_PD_MEM_LOAD:                       \
    case FK::SSE_PD_MEM_STORE: case FK::SSE_NP_MEM_LOAD: case FK::SSE_NP_MEM_STORE:                      \
    case FK::MOV_RI_REG_IMM: case FK::MOV_RI_REG_IMM_WITH_IMM32SX: case FK::IMUL_RR_2OP:                 \
    case FK::IMUL_RI_3OP: case FK::SHIFT_BY_SIZE_IMM: case FK::MOVX_RR_SIGNED:                           \
    case FK::AVX_MASK_MEM_STORE: case FK::AVX_GATHER_RM_MEM: case FK::AVX_PMOVMSKB_YMM_R:                \
    case FK::AVX_CVT_FROM_FP_MEM: case FK::AVX_SCALAR_3OP_RRI:                                           \
    case FK::AVX_GPR_FROM_XMM_RI: case FK::KMASK_FROM_GPR: case FK::GPR_FROM_KMASK: case FK::KMASK_RR: \
    case FK::KMASK_MEM_LOAD: case FK::KMASK_MEM_STORE: case FK::KMASK_3OP: case FK::KMASK_TEST_RR:     \
    case FK::KMASK_RRI

EvexForm evexFormOf(InstrDesc::FasmKind k) {
    using FK = InstrDesc::FasmKind;
    auto reg = [](std::initializer_list<const char*> t) {
        EvexForm f;
        f.kind = EvexForm::Kind::Reg;
        f.templates = t;
        return f;
    };
    auto mem = [](EvexMemShape s) {
        EvexForm f;
        f.kind = EvexForm::Kind::Mem;
        f.memShape = s;
        return f;
    };
    auto fixed128 = [&](std::initializer_list<const char*> t) {
        EvexForm f = reg(t);
        f.fixed128 = true;
        return f;
    };
    auto memFixed128 = [&](EvexMemShape s) {
        EvexForm f = mem(s);
        f.fixed128 = true;
        return f;
    };
    // EVEX only (no VEX twin): the routing row the probe uses in place of one -- the ModR/M rule
    // (a /digit's taken from the probe: infer_evex_reg), the operand in vvvv if any, an imm8 or not.
    const auto rdReg = ModRm::make(ModRm::Mod::RegReg);   // rd in reg, rs2 (or rs1) in rm
    auto evexOnly = [&](const char* t, decltype(rdReg) modrm, uint16_t vvvv, uint8_t immSize) {
        EvexForm f = reg({t});
        f.evexOnly = true;
        f.routing.has_modrm = true;
        f.routing.modrm_rule = modrm;
        f.routing.vex_info = vvvv;
        f.routing.imm_size = immSize;
        return f;
    };
    switch (k) {
    case FK::AVX_3OP_RR:                return reg({"Zd, Z1, Z2"});
    case FK::AVX_2OP_RR:                return reg({"Zd, Z1"});
    case FK::AVX_2OP_RRI:               return reg({"Zd, Z1, #"});
    case FK::AVX_SHIFT_IMM_RRI:         return reg({"Zd, Z1, #"});   // vvvv the destination, as in VEX
    case FK::EVEX_EXTRACT_256_RRI:      // AVX_EXTRACT_RRI's routing one size up: source in reg, dest in rm
        return evexOnly("Yd, Z1, #", ModRm::make_swapped(ModRm::Mod::RegReg), 0, 1);
    case FK::EVEX_INSERT_256_RRI:       // AVX_INSERT_RRI's routing, one size up
        return evexOnly("Zd, Z1, Y2, #", rdReg, Vex::kVvvvFromRs1, 1);
    case FK::EVEX_EXTRACT_128_RRI:      // EVEX_EXTRACT_256_RRI's routing, an xmm destination
        return evexOnly("Xd, Z1, #", ModRm::make_swapped(ModRm::Mod::RegReg), 0, 1);
    case FK::EVEX_INSERT_128_RRI:       // EVEX_INSERT_256_RRI's routing, an xmm inserted
        return evexOnly("Zd, Z1, X2, #", rdReg, Vex::kVvvvFromRs1, 1);
    case FK::EVEX_3OP_RRI:              // EVEX_3OP_RR's routing plus an imm8
        return evexOnly("Zd, Z1, Z2, #", rdReg, Vex::kVvvvFromRs1, 1);
    case FK::EVEX_SHIFT_IMM_RRI:        // AVX_SHIFT_IMM_RRI's: the destination in vvvv, a /digit in reg
        return evexOnly("Zd, Z1, #", ModRm::make_with_ext(ModRm::Mod::RegReg, 0), Vex::kVvvvFromRd, 1);
    case FK::EVEX_3OP_RR:               // AVX_3OP_RR's routing
        return evexOnly("Zd, Z1, Z2", rdReg, Vex::kVvvvFromRs1, 0);
    case FK::EVEX_CMP_K_RRI:            // AVX_3OP_RRI's routing, a k destination
        return evexOnly("Kd, Z1, Z2, #", rdReg, Vex::kVvvvFromRs1, 1);
    case FK::EVEX_VEC_FROM_K:           // rd in reg, the k in rm, no vvvv
        return evexOnly("Zd, K1", rdReg, 0, 0);
    case FK::EVEX_COMPRESS_RR:          // EVEX_EXTRACT_256_RRI's routing, one width, no imm8
        return evexOnly("Zd, Z1", ModRm::make_swapped(ModRm::Mod::RegReg), 0, 0);
    case FK::AVX_3OP_RRI:               return reg({"Zd, Z1, Z2, #"});
    // A GPR <-> xmm move (VMOVD / VMOVQ): 128 bits only, the GPR's width by the mnemonic, so
    // the 32-bit spelling is tried first (FASM refuses `vmovq xmm, r32`, and would take
    // `vmovd` with an r64 as the W1 form).
    case FK::AVX_XMM_FROM_GPR:          return fixed128({"Xd, D1", "Xd, Q1"});
    case FK::AVX_GPR_FROM_XMM:          return fixed128({"Dd, X1", "Qd, X1"});
    // The scalars (avx512.md P8): one length, 128 bits, whatever the instruction's size (EVEX.LIG),
    // with the VEX probes' operand order. Their register forms as the GPR <-> xmm moves', their
    // memory forms at xmm only (memFixed128).
    case FK::AVX_SCALAR_3OP_RR:         return fixed128({"Xd, X1, X2"});
    case FK::AVX_2OP_RR_XMM:            return fixed128({"Xd, X1"});
    case FK::AVX_CVT_TO_FP:             return fixed128({"Xd, X1, Q2"});
    case FK::AVX_CVT_TO_FP_R32:         return fixed128({"Xd, X1, D2"});
    case FK::AVX_CVT_FROM_FP:           return fixed128({"Qd, X1"});
    case FK::AVX_CVT_FROM_FP_R32:       return fixed128({"Dd, X1"});
    case FK::AVX_SCALAR_MEM_LOAD:       return memFixed128(EvexMemShape::Load);
    case FK::AVX_SCALAR_MEM_STORE:      return memFixed128(EvexMemShape::Store);
    case FK::AVX_SCALAR_3OP_RM_MEM:     return memFixed128(EvexMemShape::ThreeOp);
    case FK::AVX_BROADCAST_RR:          return reg({"Zd, X1"});
    case FK::AVX_WIDEN_RR:              return reg({"Zd, Y1"});
    case FK::AVX_2OP_ASYM_XMM_YMM:      return reg({"Yd, Z1"});
    case FK::AVX_NARROW_RRI:            return reg({"Yd, Z1, #"});
    case FK::AVX_NARROW_STORE_I:        return mem(EvexMemShape::StoreImm);
    case FK::AVX_MEM_LOAD:              return mem(EvexMemShape::Load);
    case FK::AVX_MEM_STORE:             return mem(EvexMemShape::Store);
    case FK::AVX_PACKED_3OP_RM_MEM:
    case FK::AVX_PACKED_3OP_RM_MEM_YMM: return mem(EvexMemShape::ThreeOp);
    case FK::EVEX_CMP_K_RMI:            return mem(EvexMemShape::CmpK);   // EVEX only: no VEX twin
    case FK::EVEX_GATHER:               return mem(EvexMemShape::Gather);
    case FK::EVEX_GATHER_HALF_INDEX:    return mem(EvexMemShape::GatherHalf);
    // Not probed: the scalar compare and round (EVEX writes a k register / is VRNDSCALE), 128-bit inserts /
    // extracts (different ops at zmm), and the VEX-only shapes (D7: blendv, movemask, masked moves,
    // vector-mask gathers).
    PREPHORM_CASES_NOT_A_PACKED_LENGTH_KIND:
    case FK::AVX_BLENDV_RR: case FK::AVX_EXTRACT_RRI: case FK::AVX_INSERT_RRI: case FK::AVX_INSERT_RM_MEM_I:
        return EvexForm{};
    default:
        throw std::logic_error("evexFormOf: FasmKind " + std::to_string(static_cast<int>(k)) +
                               " has no EVEX answer -- add it to the table");
    }
}

const char* vecLengthTemplateOf(InstrDesc::FasmKind k) {
    using FK = InstrDesc::FasmKind;
    switch (k) {
    case FK::AVX_3OP_RR:                return "Zd, Z1, Z2";
    case FK::AVX_2OP_RR:                return "Zd, Z1";
    case FK::AVX_2OP_RRI:               return "Zd, Z1, #";
    case FK::AVX_3OP_RRI:               return "Zd, Z1, Z2, #";
    case FK::AVX_BROADCAST_RR:          return "Zd, X1";
    case FK::AVX_WIDEN_RR:              return "Zd, Y1";
    case FK::AVX_2OP_ASYM_XMM_YMM:      return "Yd, Z1";
    case FK::AVX_NARROW_RRI:            return "Yd, Z1, #";
    case FK::AVX_NARROW_STORE_I:        return "M, Z1, #";
    case FK::AVX_BLENDV_RR:             return "Zd, Z1, Z2, Z3";
    case FK::AVX_INSERT_RRI:            return "Zd, Z1, X2, #";
    case FK::AVX_EXTRACT_RRI:           return "Xd, Z1, #";
    case FK::AVX_MEM_LOAD:              return "Zd, M";
    case FK::AVX_MEM_STORE:             return "M, Z1";
    case FK::AVX_PACKED_3OP_RM_MEM:
    case FK::AVX_PACKED_3OP_RM_MEM_YMM: return "Zd, Z1, M";
    case FK::AVX_INSERT_RM_MEM_I:       return "Zd, Z1, M, #";
    case FK::AVX_SHIFT_IMM_RRI:         return "Zd, Z1, #";
    case FK::EVEX_EXTRACT_256_RRI:      return "Yd, Z1, #";
    case FK::EVEX_INSERT_256_RRI:       return "Zd, Z1, Y2, #";
    case FK::EVEX_EXTRACT_128_RRI:      return "Xd, Z1, #";
    case FK::EVEX_INSERT_128_RRI:       return "Zd, Z1, X2, #";
    case FK::EVEX_3OP_RRI:              return "Zd, Z1, Z2, #";
    case FK::EVEX_SHIFT_IMM_RRI:        return "Zd, Z1, #";
    case FK::EVEX_3OP_RR:               return "Zd, Z1, Z2";
    case FK::EVEX_CMP_K_RRI:            return "Kd, Z1, Z2, #";
    case FK::EVEX_CMP_K_RMI:            return "Kd, Z1, M, #";
    // A gather's operands are no register template (the index sits in the address, a mask is
    // mandatory): its lengths are the AVX-512VL forms it has at every width.
    case FK::EVEX_GATHER: case FK::EVEX_GATHER_HALF_INDEX:
        return nullptr;
    case FK::EVEX_VEC_FROM_K:           return "Zd, K1";
    case FK::EVEX_COMPRESS_RR:          return "Zd, Z1";
    // A length that is not the size (scalars, the xmm-only form), GPR
    // operands, every length present (masked moves, gathers, the movemask), or no vector at all.
    PREPHORM_CASES_NOT_A_PACKED_LENGTH_KIND:
    // A GPR <-> xmm move and the scalars: 128 bits whatever the size (evexFormOf's fixed128).
    case FK::AVX_XMM_FROM_GPR: case FK::AVX_GPR_FROM_XMM:
    case FK::AVX_SCALAR_3OP_RR: case FK::AVX_2OP_RR_XMM: case FK::AVX_CVT_TO_FP: case FK::AVX_CVT_TO_FP_R32:
    case FK::AVX_CVT_FROM_FP: case FK::AVX_CVT_FROM_FP_R32: case FK::AVX_SCALAR_MEM_LOAD:
    case FK::AVX_SCALAR_MEM_STORE: case FK::AVX_SCALAR_3OP_RM_MEM:
        return nullptr;
    default:
        throw std::logic_error("vecLengthTemplateOf: FasmKind " + std::to_string(static_cast<int>(k)) +
                               " has no length answer -- add it to the table");
    }
}

bool mark_missing_lengths(const InstrDesc& d, InferResult& r) {
    const char* tmpl = vecLengthTemplateOf(d.fasm_kind);
    if (!tmpl || !r.ok) return true;
    constexpr int kLow[4] = {1, 3, 0, 2};
    constexpr int kHigh[4] = {17, 25, 8, 12};
    auto has = [&](const char* mn, const int* regs, unsigned len) {
        std::vector<uint8_t> bytes;
        std::string refused;
        return fasm_assemble(std::string(mn) + " " + evex_reg_operands(tmpl, regs, 1, len), bytes, refused);
    };
    // The VEX rows: the probes at 128 and 256 with low registers. A row's own (probed) length
    // must be one of them, or the template is not this kind's.
    const bool v16 = has(d.fasm_mnemonic, kLow, 16), v32 = has(d.fasm_mnemonic, kLow, 32);
    for (SubInfer& sub : r.subs)
        for (EncRow& row : sub.variants) {
            if (!(row.vex_info & Vex::kIsVex)) continue;
            if ((row.vex_info & Vex::kL) ? !v32 : !v16) {
                r = failf("`%s` length probe `%s`: FASM refuses the row's own length", d.fasm_mnemonic, tmpl);
                return false;
            }
            row.vex_info = static_cast<uint16_t>(row.vex_info | Vex::kSizedLength | (v16 ? 0 : Vex::kNo128) |
                                                 (v32 ? 0 : Vex::kNo256));
        }
    // The EVEX rows: 128 and 256 with registers above 15 (512 is where they were probed).
    if (!r.evexSubs.empty()) {
        const char* mn = d.evex_mnemonic ? d.evex_mnemonic : d.fasm_mnemonic;
        if (!has(mn, kHigh, 64)) {
            r = failf("`%s` length probe `%s`: FASM refuses the EVEX rows' zmm form", mn, tmpl);
            return false;
        }
        const uint16_t missing = static_cast<uint16_t>((has(mn, kHigh, 16) ? 0 : Evex::kNo128) |
                                                       (has(mn, kHigh, 32) ? 0 : Evex::kNo256));
        for (SubInfer& sub : r.evexSubs)
            for (EncRow& row : sub.variants) row.evex_info = static_cast<uint16_t>(row.evex_info | missing);
    }
    return true;
}

void infer_evex_reg(const char* mnemonic, bool required, const std::vector<const char*>& templates,
                    const EncRow* evexOnlyRow, bool fixed128, InferResult& r) {
    if (evexOnlyRow) {
        if (!r.subs.empty()) {
            r = failf("`%s` EVEX-only form: the op has a VEX inference too", mnemonic);
            return;
        }
    } else if (r.subs.size() != 1 || r.subs[0].variants.size() != 1) {
        r = failf("`%s` EVEX register form: the VEX inference is not one single-row cell", mnemonic);
        return;
    }
    const EncRow vexRow = evexOnlyRow ? *evexOnlyRow : r.subs[0].variants[0];
    const uint16_t routing = vexRow.vex_info & kVexRoutingBits;
    // Registers for rd, rs1, rs2, rs3. The first set gives the row; the others put a register
    // above 15 in every field, so the probes cover R', V', X and B.
    // A fixed-128 form is probed at 128 bits, every vector register above 15 (else it is VEX).
    constexpr int kRegs[4][4] = {{1, 3, 0, 2}, {17, 25, 8, 12}, {9, 31, 23, 19}, {30, 6, 16, 28}};
    constexpr int64_t kImm = 5;
    const unsigned probeLen = fixed128 ? 16u : 64u;
    const uint16_t fixedBit = fixed128 ? Evex::kFixed128 : 0;
    for (const char* tmpl : templates) {
        SubInfer sub{};
        const EvexTemplateSlots ts = evex_template_slots(tmpl);
        const bool* usesSlot = ts.uses;
        auto slotReg = [&](const int* regs, int s) { return ts.reg(regs, s); };
        for (const auto& set : kRegs) {
            int high[4];
            if (fixed128) evex_fixed128_regs(ts, set, high);
            const int* regs = fixed128 ? high : set;
            std::vector<uint8_t> bytes;
            std::string err;
            if (!fasm_assemble(std::string(mnemonic) + " " + evex_reg_operands(tmpl, regs, kImm, probeLen), bytes, err)) {
                if (&set == &kRegs[0]) break;             // not this template's form
                r = fail(err);
                return;
            }
            EvexParsed ep;
            if (!parse_evex(bytes, err, mnemonic, ep)) {
                r = fail(err);
                return;
            }
            const int vvvvSlot = (routing & Vex::kVvvvFromRs1) ? 1 : (routing & Vex::kVvvvFromRs2) ? 2
                               : (routing & Vex::kVvvvFromRs3) ? 3 : (routing & Vex::kVvvvFromRd) ? 0 : -1;
            if (ep.zba != 0 || (ep.modrm >> 6) != 3 || ep.vvvv != (vvvvSlot >= 0 ? slotReg(regs, vvvvSlot) : 0)) {
                r = failf("`%s` EVEX %s: z/b/aaa=0x%X mod=%u vvvv=%u", mnemonic, tmpl, ep.zba, ep.modrm >> 6, ep.vvvv);
                return;
            }
            // A /digit in ModR/M.reg: the VEX twin's, or for an EVEX-only row the probe's own.
            const bool ext = (vexRow.modrm_rule & ModRm::kRegIsExtBit) != 0;
            const uint8_t digit = static_cast<uint8_t>((ep.modrm >> 3) & 7);
            if (ext && !evexOnlyRow &&
                digit != ((vexRow.modrm_rule & ModRm::kRegExtMask) >> ModRm::kRegExtShift)) {
                r = failf("`%s` EVEX %s: /%u, the VEX form's is another", mnemonic, tmpl, digit);
                return;
            }
            if (sub.variants.empty()) {
                EncRow& row = add_row(sub, Predicate::ALWAYS);
                row.opcode[0]  = ep.opcode_byte;
                row.opcode_len = 1;
                row.has_modrm  = true;
                row.modrm_rule = ext && evexOnlyRow ? ModRm::make_with_ext(ModRm::Mod::RegReg, digit) : vexRow.modrm_rule;
                row.imm_size   = vexRow.imm_size;
                row.vex_info   = routing;            // kIsVex clear
                row.evex_info  = static_cast<uint16_t>(ep.evex_info | fixedBit);
                sub.size = static_cast<uint8_t>(16u << ep.LL);
                if (fixed128 && sub.size != 16) {
                    r = failf("`%s` EVEX %s: a fixed-128 form FASM encodes at %u bits", mnemonic, tmpl, sub.size * 8u);
                    return;
                }
            } else if ((ep.evex_info | fixedBit) != sub.variants[0].evex_info ||
                       ep.opcode_byte != sub.variants[0].opcode[0] || (16u << ep.LL) != sub.size) {
                r = failf("`%s` EVEX %s: the probes disagree on the prefix, opcode or length", mnemonic, tmpl);
                return;
            }
            ProbeRecord pr;
            pr.rd_idx  = usesSlot[0] ? slotReg(regs, 0) : 0;
            pr.rs1_idx = usesSlot[1] ? slotReg(regs, 1) : 0;
            pr.rs2_idx = usesSlot[2] ? slotReg(regs, 2) : -1;
            pr.rs3_idx = usesSlot[3] ? slotReg(regs, 3) : -1;
            pr.imm     = vexRow.imm_size ? kImm : 0;
            pr.disp    = 0;
            pr.fasm_bytes = bytes;
            sub.probes.push_back(pr);
        }
        if (!sub.variants.empty()) {
            r.evexSubs.push_back(std::move(sub));
            return;
        }
    }
    if (required) r = failf("`%s`: FASM has no EVEX form of the named mnemonic in any template", mnemonic);
}

// ----- EVEX memory forms (disp8*N) --------------------------------------------

bool isEvexGatherShape(EvexMemShape s) { return s == EvexMemShape::Gather || s == EvexMemShape::GatherHalf; }
bool isEvexStoreShape(EvexMemShape s) { return s == EvexMemShape::Store || s == EvexMemShape::StoreImm; }
int64_t evexMemImm(EvexMemShape s) { return s == EvexMemShape::CmpK || s == EvexMemShape::StoreImm ? 5 : 0; }

std::string evex_mem_operands(EvexMemShape shape, char width, int reg, int src, const std::string& addr) {
    const std::string r = std::string(1, width) + "mm" + std::to_string(reg);
    if (isEvexGatherShape(shape)) {
        // The index (`src`) after the address's base: `rcx + 64` is `rcx + zmm25*8 + 64`.
        const char iw = shape == EvexMemShape::Gather ? width : (width == 'z' ? 'y' : 'x');
        const size_t sp = addr.find(' ');
        const std::string base = sp == std::string::npos ? addr : addr.substr(0, sp);
        const std::string rest = sp == std::string::npos ? std::string() : addr.substr(sp);
        return r + "{k1}, [" + base + " + " + std::string(1, iw) + "mm" + std::to_string(src) + "*8" + rest + "]";
    }
    switch (shape) {
    case EvexMemShape::Load:    return r + ", [" + addr + "]";
    case EvexMemShape::Store:   return "[" + addr + "], " + r;
    case EvexMemShape::StoreImm: return "[" + addr + "], " + r + ", 5";
    case EvexMemShape::ThreeOp: return r + ", " + std::string(1, width) + "mm" + std::to_string(src) + ", [" + addr + "]";
    case EvexMemShape::CmpK:    // the k register within the eight, the predicate 5 (as the reg forms' probes)
        return "k" + std::to_string(evex_k_reg(reg)) + ", " + std::string(1, width) + "mm" + std::to_string(src) +
               ", [" + addr + "], 5";
    case EvexMemShape::Gather: case EvexMemShape::GatherHalf:
        break;   // above
    }
    throw std::logic_error("evex_mem_operands: unhandled EvexMemShape");
}

// N (disp8*N) for `mnemonic` at length `width` (x / y / z), read off FASM's encoding of
// `[rcx + 64]` with registers above 15 (so FASM must use EVEX even at 128 and 256 bits);
// 0 when FASM has no form at that length. False with the reason when the probe does not
// decode as a compressed disp8.
bool evex_n_at(const char* mnemonic, EvexMemShape shape, char width, int& n, std::string& err) {
    n = 0;
    std::vector<uint8_t> bytes;
    std::string refused;
    if (!fasm_assemble(std::string(mnemonic) + " " + evex_mem_operands(shape, width, 17, 25, "rcx + 64"),
                       bytes, refused))
        return true;
    EvexParsed ep;
    if (!parse_evex(bytes, err, mnemonic, ep)) return false;
    // base rcx: ModR/M at 5, the disp8 at 6 -- or, a gather's SIB byte (rm 100) at 6, at 7
    const size_t at = (ep.modrm & 7) == 4 ? 7 : 6;
    if ((ep.modrm >> 6) != 1 || bytes.size() < at + 1) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "`%s` EVEX mem at %cmm: [rcx + 64] not a disp8 (mod %u)", mnemonic,
                      width, ep.modrm >> 6);
        err = buf;
        return false;
    }
    const int disp8 = static_cast<int8_t>(bytes[at]);
    if (disp8 <= 0 || 64 % disp8 != 0) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "`%s` EVEX mem at %cmm: disp8 %d is no N of 64", mnemonic, width, disp8);
        err = buf;
        return false;
    }
    n = 64 / disp8;
    return true;
}

void infer_evex_mem(const char* mnemonic, bool required, EvexMemShape shape, bool fixed128, InferResult& r) {
    // The tuple type: N at each length FASM has, scaling with the length (vector tuples) or
    // constant (scalar and tuple forms). At least two lengths must say which, but for a fixed-128
    // form, whose one length (xmm) is its element's N.
    constexpr char kWidths[3] = {'x', 'y', 'z'};
    int n[3] = {0, 0, 0};
    std::string err;
    for (int i = 0; i < (fixed128 ? 1 : 3); ++i)
        if (!evex_n_at(mnemonic, shape, kWidths[i], n[i], err)) {
            r = fail(err);
            return;
        }
    // The length the rows are probed at, and N there.
    const char rowWidth = fixed128 ? 'x' : 'z';
    const int nRow = fixed128 ? n[0] : n[2];
    if (nRow == 0) {                                    // no form at that length: VEX-only (D7)
        if (required) r = failf("`%s`: FASM has no %cmm form of the named EVEX mnemonic", mnemonic, rowWidth);
        return;
    }
    bool scales = !fixed128, constant = true;
    int lengths = fixed128 ? 2 : 0;
    for (int i = 0; i < 3 && !fixed128; ++i) {
        if (n[i] == 0) continue;
        ++lengths;
        if (n[i] * (4 >> i) != n[2]) scales = false;    // x: n*4, y: n*2, z: n
        if (n[i] != n[2]) constant = false;
    }
    if (lengths < 2 || scales == constant) {
        r = failf("`%s` EVEX mem: N at xmm/ymm/zmm = %d/%d/%d gives no tuple rule", mnemonic, n[0], n[1], n[2]);
        return;
    }
    const int n128 = scales ? n[2] / 4 : nRow;
    int log2n = 0;
    while ((1 << log2n) < n128) ++log2n;
    if ((1 << log2n) != n128 || log2n > 4) {
        r = failf("`%s` EVEX mem: N at 128 bits = %d, not a power of two up to 16", mnemonic, n128);
        return;
    }
    const uint16_t fixedBit = fixed128 ? Evex::kFixed128 : 0;
    const uint16_t tuple = static_cast<uint16_t>((log2n << Evex::kN128Shift) | (scales ? Evex::kNScales : 0) |
                                                 fixedBit);

    // The rows at the probed length, one per displacement form: [base], [base + N] (disp8 1),
    // [base + 0x10000]. `modBits` is the ModR/M.mod FASM must write; `mod` the row's rule value for it.
    struct Form { int64_t disp; ModRm::Mod mod; uint8_t modBits; uint8_t dispBytes; Predicate predicate; };
    const Form forms[3] = {
        {0, ModRm::Mod::MemNoDisp, 0b00, 0, Predicate::DISP_ZERO_BASE_OK},
        {nRow, ModRm::Mod::MemDisp8, 0b01, 1, Predicate::DISP_FITS_I8},
        {0x10000, ModRm::Mod::MemDisp32, 0b10, 4, Predicate::ALWAYS},
    };
    // Low registers and base rcx give the row; registers above 15 and base r9 a second probe. A
    // fixed-128 form is VEX with low registers at its one length, so both of its probes are high.
    struct Regs { int data, src, base; const char* baseName; };
    constexpr Regs kRegsVec[2] = {{1, 3, 1, "rcx"}, {17, 25, 9, "r9"}};
    constexpr Regs kRegsFixed[2] = {{17, 25, 1, "rcx"}, {30, 22, 9, "r9"}};
    const Regs* kRegs = fixed128 ? kRegsFixed : kRegsVec;
    const unsigned rowLL = fixed128 ? 0 : 2;
    SubInfer sub{};
    sub.size = fixed128 ? 16 : 64;
    for (uint8_t vi = 0; vi < 3; ++vi) {
        const Form& f = forms[vi];
        for (int gi = 0; gi < 2; ++gi) {
            const Regs& g = kRegs[gi];
            const std::string addr = f.disp ? std::string(g.baseName) + " + " + std::to_string(f.disp) : g.baseName;
            std::vector<uint8_t> bytes;
            if (!fasm_assemble(std::string(mnemonic) + " " + evex_mem_operands(shape, rowWidth, g.data, g.src, addr),
                               bytes, err)) {
                r = fail(err);
                return;
            }
            EvexParsed ep;
            if (!parse_evex(bytes, err, mnemonic, ep)) {
                r = fail(err);
                return;
            }
            // A gather: k1 in aaa, a SIB byte (rm 100) whose base is the probe's (low bits 1),
            // and vvvv unused but for V', the index's fifth bit.
            const bool gather = isEvexGatherShape(shape);
            const bool rmOk = gather ? ((ep.modrm & 7) == 4 && bytes.size() > 6 && (bytes[6] & 7) == 1)
                                     : (ep.modrm & 7) == 1;
            const bool vvvvOk = gather ? (ep.vvvv & 0x0F) == 0
                              : !((shape == EvexMemShape::ThreeOp || shape == EvexMemShape::CmpK) && ep.vvvv != g.src);
            if (ep.LL != rowLL || ep.zba != (gather ? 1 : 0) || (ep.modrm >> 6) != f.modBits || !rmOk || !vvvvOk) {
                r = failf("`%s` EVEX mem: L'L=%u z/b/aaa=0x%X ModR/M=0x%02X vvvv=%u for %s", mnemonic, ep.LL,
                          ep.zba, ep.modrm, ep.vvvv, addr.c_str());
                return;
            }
            if (gi == 0) {
                EncRow& row = add_row(sub, f.predicate);
                row.opcode[0]  = ep.opcode_byte;
                row.opcode_len = 1;
                row.has_modrm  = true;
                row.modrm_rule = static_cast<uint8_t>(static_cast<uint8_t>(f.mod) |
                                                      (isEvexStoreShape(shape) ? ModRm::kRegFromRs1 : 0));
                row.disp_size  = f.dispBytes;
                const bool viaVvvv = shape == EvexMemShape::ThreeOp || shape == EvexMemShape::CmpK;
                row.vex_info   = viaVvvv ? Vex::kVvvvFromRs1 : 0;   // the routing
                row.imm_size   = evexMemImm(shape) != 0 ? 1 : 0;
                row.evex_info  = static_cast<uint16_t>(ep.evex_info | tuple);
            } else if ((ep.evex_info | tuple) != sub.variants.back().evex_info ||
                       ep.opcode_byte != sub.variants.back().opcode[0]) {
                r = failf("`%s` EVEX mem: the probes disagree on the prefix or opcode", mnemonic);
                return;
            }
            ProbeRecord pr;
            switch (shape) {
            case EvexMemShape::Load:
                pr.rd_idx = g.data; pr.rs1_idx = g.base; pr.base_pos = MemBasePos::Rs1; break;
            case EvexMemShape::Store: case EvexMemShape::StoreImm:
                pr.rd_idx = g.base; pr.rs1_idx = g.data; pr.base_pos = MemBasePos::Rd; break;
            case EvexMemShape::ThreeOp:
                pr.rd_idx = g.data; pr.rs1_idx = g.src; pr.rs2_idx = g.base; pr.base_pos = MemBasePos::Rs2; break;
            case EvexMemShape::CmpK:
                pr.rd_idx = evex_k_reg(g.data); pr.rs1_idx = g.src; pr.rs2_idx = g.base;
                pr.base_pos = MemBasePos::Rs2; break;
            case EvexMemShape::Gather: case EvexMemShape::GatherHalf:
                pr.rd_idx = g.data; pr.rs1_idx = -1; pr.rs2_idx = g.base; pr.rs3_idx = g.src; pr.scale = 8;
                pr.mask_idx = 1; pr.base_pos = MemBasePos::Rs2; break;
            }
            pr.imm = evexMemImm(shape);
            pr.disp = f.disp;
            pr.variant_idx = vi;
            pr.fasm_bytes = bytes;
            sub.probes.push_back(pr);
        }
    }

    // The disp8*N boundaries, FASM deciding: a displacement compresses to one byte exactly when
    // it is a multiple of N whose quotient fits int8 (disp8Of's rule, which the dispatcher's
    // DISP_FITS_I8 reads). N*127 and -N*128 do; N*128, -N*129 and a non-multiple do not. Each
    // is checked against FASM's choice of form and kept as a probe of that row.
    const int64_t N = nRow;
    for (const int64_t disp : {N * 127, N * 128, -N * 128, -N * 129, N * 3 + 1}) {
        const bool fits = disp % N == 0 && disp / N >= -128 && disp / N <= 127;
        const char* sign = disp < 0 ? " - " : " + ";
        const std::string addr = "rcx" + std::string(sign) + std::to_string(disp < 0 ? -disp : disp);
        std::vector<uint8_t> bytes;
        if (!fasm_assemble(std::string(mnemonic) + " " +
                               evex_mem_operands(shape, rowWidth, kRegs[0].data, kRegs[0].src, addr),
                           bytes, err)) {
            r = fail(err);
            return;
        }
        EvexParsed ep;
        if (!parse_evex(bytes, err, mnemonic, ep)) {
            r = fail(err);
            return;
        }
        if ((ep.modrm >> 6) != (fits ? 0b01 : 0b10)) {
            r = failf("`%s` EVEX mem: FASM encodes [%s] with mod %u, disp8*N (N=%lld) says %s", mnemonic,
                      addr.c_str(), ep.modrm >> 6, static_cast<long long>(N), fits ? "disp8" : "disp32");
            return;
        }
        ProbeRecord pr = sub.probes[fits ? 2 : 4];   // the rcx probe of the disp8 / disp32 row
        pr.disp = disp;
        pr.fasm_bytes = bytes;
        sub.probes.push_back(pr);
    }
    r.evexSubs.push_back(std::move(sub));
}

// ============================================================================
// infer_avx_shift_imm_rri -- a VEX per-lane shift by imm8, one op per lane
// ============================================================================
//
// `VEX.L.66.0F 7X /digit ib`: 7X by the mnemonic's lane (71 / 72 / 73 for
// W / D / Q), /digit the shift kind (2 SRL / 4 SRA / 6 SLL), which FASM
// emits in ModR/M.reg. VEX.vvvv carries the DESTINATION, ModR/M.rm the
// source. NON-RMW. One cell: `size` is the vector width, and the length
// probes (mark_missing_lengths, "Zd, Z1, #") mark the lengths it has.
InferResult infer_avx_shift_imm_rri(const char* mnemonic) {
    SubInfer sub{};
    {
        const std::string mn = mnemonic;
        std::vector<uint8_t> bytes;
        std::string err;
        VexParsed vp;
        if (!probe_vex(mnemonic, "ymm1, ymm3, 0x12", bytes, vp, err)) return fail(err);
        // FASM emits the DESTINATION (ymm1) into VEX.vvvv (~1 = 0xE) and the SOURCE (ymm3)
        // into ModR/M.rm; ModR/M.reg carries the /digit. That inversion is the row's
        // Vex::kVvvvFromRd flag below, where a standard AVX 3-op RR keeps a source in vvvv.
        if (vp.vvvv_inverted != 0x0E)
            return failf("`%s` AVX shift-imm: vvvv = 0x%X, expected 0xE (~ymm1 = dest)", mn.c_str(),
                         vp.vvvv_inverted);
        if (vp.rm_modrm != 3)
            return failf("`%s` AVX shift-imm: rm = %u, expected 3 (ymm3 = source)", mn.c_str(), vp.rm_modrm);
        if (bytes.empty() || bytes.back() != 0x12)
            return failf("`%s` AVX shift-imm: trailing = 0x%02X, expected 0x12", mn.c_str(),
                         bytes.empty() ? 0 : bytes.back());

        EncRow& row = vex_row(sub, vp, Predicate::ALWAYS,
                              ModRm::make_with_ext(ModRm::Mod::RegReg, vp.reg_modrm));
        row.vex_info   = vp.vex_info | Vex::kVvvvFromRd;
        row.imm_size   = 1;

        ProbeRecord pr;
        pr.rd_idx     = 1;     // ymm1 (destination, in vvvv)
        pr.rs1_idx    = 3;     // ymm3 (source, in ModR/M.rm)
        pr.imm        = 0x12;
        pr.disp       = 0;
        pr.fasm_bytes = bytes;
        sub.probes.push_back(pr);
    }
    return one_cell(std::move(sub));
}

// ----- AVX memory load/store ----------------------------------------------

// A VEX memory load / store, probed with register `reg` (index 1): `ymm1` for the packed
// moves, `xmm1` for the scalar VMOVSD / VMOVSS, which have no ymm form. A masked store
// (`mask`, index 3) names it between the address and the value; it rides in VEX.vvvv. `imm8`: a
// trailing imm8 follows (VCVTPS2PH), probed as 0 and checked after the displacement.
static InferResult infer_avx_mem_with(const char* mnemonic, bool is_store, const char* reg,
                                      const char* mask, bool imm8) {
    auto operands = [&](const DispForm& form) {
        const std::string addr = std::string("[rcx") + form.suffix + "]";
        return (is_store ? addr + ", " + (mask ? std::string(mask) + ", " : "") + reg
                         : std::string(reg) + ", " + addr) + (imm8 ? ", 0" : "");
    };
    auto each = [&](SubInfer& sub, uint8_t vi, const DispForm& form,
                    const std::vector<uint8_t>& bytes, const VexParsed& vp) -> InferResult {
        if (mask && vp.vvvv_inverted != 0x0C) {
            return failf("`%s` AVX masked store: vvvv = 0x%X, expected 0xC (~%s)",
                          mnemonic, vp.vvvv_inverted, mask);
        }

        // Memory form: rm=base(rcx=001), reg=ymm1=001, the mod / disp of `form`.
        if (vp.rm_modrm != 1) {
            return failf("`%s` AVX mem: rm=%u, expected 1 (rcx base)",
                mnemonic, vp.rm_modrm);
        }
        if (vp.reg_modrm != 1) {
            return failf("`%s` AVX mem: reg=%u, expected 1 (%s)",
                mnemonic, vp.reg_modrm, reg);
        }
        const std::string bad = check_vex_mem_disp(bytes, vp.modrm_off, vp.payload_off, form,
                                                   mnemonic);
        if (!bad.empty()) return fail(bad);
        const size_t imm_off = vp.payload_off + form.dispBytes;
        if (imm8 && (bytes.size() != imm_off + 1 || bytes[imm_off] != 0x00))
            return failf("`%s` AVX mem: no trailing imm8 0x00 after the displacement", mnemonic);

        uint8_t modrm_rule = static_cast<uint8_t>(form.mod);
        if (is_store) modrm_rule |= ModRm::kRegFromRs1;
        EncRow& row = vex_mem_row(sub, vp, form, modrm_rule);
        row.imm_size   = imm8 ? 1 : 0;
        row.vex_info   = vp.vex_info | (mask ? Vex::kVvvvFromRs3 : 0);

        // Both slots hold index 1 either way -- FASM probes `xmm1` and `rcx`, whose
        // low3 both encode as 1 -- so the load and store probes are byte-identical.
        // What differs is which slot MEANS the memory base, and that is the part
        // the self-check needs: rs1 for a load (rd = xmm data), rd for a store
        // (rs1 = xmm data).
        ProbeRecord rec{ 1, 1, 0, form.disp, bytes };
        rec.base_pos = is_store ? MemBasePos::Rd : MemBasePos::Rs1;
        if (mask) rec.rs3_idx = 3;
        rec.variant_idx = vi;
        sub.probes.push_back(std::move(rec));
        return form_ok();
    };
    return infer_vex_mem_forms(mnemonic, operands, each);
}

InferResult infer_avx_mem(const char* mnemonic, bool is_store) {
    return infer_avx_mem_with(mnemonic, is_store, "ymm1", nullptr, false);
}

InferResult infer_avx_store_imm(const char* mnemonic) {
    return infer_avx_mem_with(mnemonic, /*is_store=*/true, "ymm1", nullptr, /*imm8=*/true);
}

InferResult infer_avx_scalar_mem(const char* mnemonic, bool is_store) {
    return infer_avx_mem_with(mnemonic, is_store, "xmm1", nullptr, false);
}

InferResult infer_kmov_mem(const char* mnemonic, bool is_store) {
    return infer_avx_mem_with(mnemonic, is_store, "k1", nullptr, false);
}

// VCVTTSD2SI r64, m64: a load whose register is the GPR destination (rcx, index 1 as
// xmm1 is), so the memory probe applies as it is; VEX.W1 is the r64.
InferResult infer_avx_cvt_from_fp_mem(const char* mnemonic) {
    InferResult r = infer_avx_mem_with(mnemonic, /*is_store=*/false, "rcx", nullptr, false);
    if (!r.ok) return r;
    for (const EncRow& row : r.subs[0].variants) {
        if ((row.vex_info & Vex::kW) == 0) {
            return failf("`%s` AVX convert from memory : VEX.W0, expected W1 (r64)",
                          mnemonic);
        }
    }
    return r;
}

InferResult infer_avx_mask_store(const char* mnemonic) {
    return infer_avx_mem_with(mnemonic, /*is_store=*/true, "ymm1", "ymm3", false);
}


InferResult infer_mov_ri_reg_imm(const char* mnemonic) {
    // Imm values must force FASM into the desired form. At size=8,
    // FASM picks the shorter ModR/M-based C7+imm32 form when the imm
    // fits in int32; we want the B8+r imm64 reg-in-opcode form, so the
    // probe imm must exceed int32 range (use 0x100000000 = 4GB+0).
    const InferMovRIConfig cfgs[] = {
        { 1, "al",  "cl",  "r9b", 0x42,         1, 0,    false },
        { 2, "ax",  "cx",  "r9w", 0x100,        2, 0x66, false },
        { 4, "eax", "ecx", "r9d", 0x100,        4, 0,    false },
        { 8, "rax", "rcx", "r9",  0x100000000LL,8, 0,    true  },
    };
    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (const auto& cfg : cfgs) {
        std::string err;
        SubInfer sub = infer_mov_ri_reg_imm_at_size(mnemonic, cfg, err);
        if (!err.empty()) return fail(err);
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// Same as infer_mov_ri_reg_imm, but with an additional size=8
// IMM_FITS_I32 variant using opcode 0xC7 /0 + imm32 sign-extended.
// The C7 row is STRUCTURALLY DIFFERENT from B8+r : it has a ModR/M
// byte (mod=11 reg=/0 rm=rd.low3) and a 4-byte imm instead of a
// reg-in-opcode + 8-byte imm. We reuse infer_digit_rd_at_size to probe it
// (FASM emits the C7 form when imm fits in i32 ; the bytes match
// the structure infer_digit_rd_at_size expects -- prefix + REX + opcode +
// ModR/M + imm). The result becomes variant 0 (IMM_FITS_I32) of the
// size=8 cell ; the existing B8+r row becomes variant 1 (ALWAYS).
InferResult infer_mov_ri_reg_imm_with_imm32sx(const char* mnemonic) {
    InferResult base = infer_mov_ri_reg_imm(mnemonic);
    if (!base.ok) return base;

    // Probe the C7 /0 imm32sx variant at size=8 only. Use imm=5 to
    // force FASM into the shorter form ; FASM's choice is purely
    // size-based here, so any imm in i32 works.
    std::string err;
    SubInfer short_sub = infer_digit_rd_at_size(
        digit_config(mnemonic, kGprWidths[3], /*imm=*/0x05, /*imm_width=*/4, nullptr), err);
    if (!err.empty()) {
        return fail(std::string("`") + mnemonic +
                    "` size=8 imm32sx (C7 /0) variant probe failed : " + err);
    }
    short_sub.variants[0].predicate = Predicate::IMM_FITS_I32;

    // Prepend the C7 row to the size=8 cell (index 3). Existing
    // ALWAYS probes get variant_idx=1; new IMM_FITS_I32 probes get 0.
    SubInfer& cell8 = base.subs[3];
    for (auto& pr : short_sub.probes) pr.variant_idx = 0;
    for (auto& pr : cell8.probes)     pr.variant_idx = 1;
    cell8.variants.insert(cell8.variants.begin(), short_sub.variants[0]);
    cell8.probes.insert(cell8.probes.begin(),
                        short_sub.probes.begin(), short_sub.probes.end());
    return base;
}

// ============================================================================
// SSE scalar memory : `<mn> xmm, [base+disp32]` or `<mn> [base+disp32], xmm`
// ============================================================================
//
// Single sub-row per Op (no size variant for SSE scalar memory).
// Layout: [prefix] [REX?] 0x0F <opcode> <ModR/M mod=10> <disp32>
// reg = xmm operand, rm = gpr base.

// SSE scalar / packed memory load and store (and the load-fused _RM_MEM ops sharing the
// kind). The GPR memory machinery with xmm values: one probe per displacement form, so the
// encoder picks mod=00 / disp8 / disp32 from the instruction's displacement, as every GPR
// memory row does (a single disp32 row would write `[rsp]` as `[rsp + 0x00000000]`, 4 bytes
// longer than mod=00). `prefix` 0 = none (packed PS).
static InferResult infer_sse_mem_impl(const char* mnemonic,
                                      uint8_t prefix,
                                      bool is_store) {
    InferMemConfig cfg{};
    cfg.mnemonic        = mnemonic;
    cfg.size            = 0;                 // one cell (EncKind::SINGLE)
    cfg.val_baseline    = "xmm0";
    cfg.val_low         = "xmm2";
    cfg.val_hi          = "xmm9";
    cfg.base_baseline   = "rcx";
    cfg.base_low        = "rdx";
    cfg.base_hi         = "r9";
    cfg.expected_prefix = prefix;
    cfg.expect_rex_w    = false;             // SSE scalar / packed need no REX.W
    cfg.is_store        = is_store;
    cfg.mem_ptr         = "";
    std::string err;
    SubInfer sub = infer_mem_cell_with_disp_variants(cfg, err);
    if (!err.empty()) return fail(err);
    return one_cell(std::move(sub));
}

InferResult infer_sse_sd_mem_load(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0xF2, /*is_store=*/false);
}
InferResult infer_sse_sd_mem_store(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0xF2, /*is_store=*/true);
}
InferResult infer_sse_ss_mem_load(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0xF3, /*is_store=*/false);
}
InferResult infer_sse_ss_mem_store(const char* mnemonic) {
    return infer_sse_mem_impl(mnemonic, 0xF3, /*is_store=*/true);
}

InferResult infer_call_rel32(const char* mnemonic) {
    constexpr uint8_t opcode = 0xE8;
    SubInfer sub{};
    std::string err;
    std::vector<uint8_t> bytes;
    std::string snippet = std::string(mnemonic) + " near $+0x100";
    if (!fasm_assemble(snippet, bytes, err)) return fail(err);

    if (bytes.size() != 5) {
        return failf("`%s near $+0x100`: %zu bytes, expected 5 (opcode + rel32)",
            mnemonic, bytes.size());
    }
    if (bytes[0] != opcode) {
        return failf("`%s`: byte 0 = 0x%02X, expected 0x%02X",
            mnemonic, bytes[0], opcode);
    }

    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.opcode[0]  = bytes[0];
    row.opcode_len = 1;

    return one_cell(std::move(sub));
}

InferResult infer_trivial(const char* mnemonic) {
    SubInfer sub{};
    std::string err;
    std::vector<uint8_t> bytes;
    if (!fasm_assemble(mnemonic, bytes, err)) return fail(err);

    // 1..3 bytes fit the EncRow opcode array. Covers RET (1 byte C3),
    // 2-byte no-operand ops like FWAIT (9B), and 3-byte VEX no-op
    // shape like VZEROUPPER (C5 F8 77) / VZEROALL (C5 FC 77).
    if (bytes.size() < 1 || bytes.size() > 3) {
        return failf("`%s`: %zu bytes, expected 1..3 (trivial no-operand op)",
            mnemonic, bytes.size());
    }

    EncRow& row = add_row(sub, Predicate::ALWAYS);
    for (size_t i = 0; i < bytes.size(); ++i) {
        row.opcode[i] = bytes[i];
    }
    row.opcode_len = static_cast<uint8_t>(bytes.size());

    return one_cell(std::move(sub));
}

// The `<mn> rax` / `<mn> rcx` / `<mn> r9` probes of a one-GPR form, each checked for its
// length: `low_len` bytes for rax and rcx, `hi_len` for r9. `low_parts` / `hi_parts` name
// the bytes expected; false with the reason in `err`.
static bool probe_rax_rcx_r9(const char* mnemonic, size_t low_len, const char* low_parts,
                             size_t hi_len, const char* hi_parts, std::vector<uint8_t>& Brax,
                             std::vector<uint8_t>& Brcx, std::vector<uint8_t>& Br9,
                             std::string& err) {
    if (!fasm_assemble(std::string(mnemonic) + " rax", Brax, err)) return false;
    if (!fasm_assemble(std::string(mnemonic) + " rcx", Brcx, err)) return false;
    if (!fasm_assemble(std::string(mnemonic) + " r9",  Br9,  err)) return false;
    if (Brax.size() != low_len || Brcx.size() != low_len) {
        set_error(err, "`%s`: rax/rcx probe length %zu/%zu, expected %zu each (%s)",
                  mnemonic, Brax.size(), Brcx.size(), low_len, low_parts);
        return false;
    }
    if (Br9.size() != hi_len) {
        set_error(err, "`%s`: r9 probe length %zu, expected %zu (%s)", mnemonic, Br9.size(),
                  hi_len, hi_parts);
        return false;
    }
    return true;
}

InferResult infer_push_pop_r(const char* mnemonic) {
    SubInfer sub{};
    std::string err;

    // Three probes : `<mn> rax` / `<mn> rcx` / `<mn> r9`.
    // For 64-bit PUSH/POP, rax/rcx don't need REX (PUSH r64 is default
    // in 64-bit mode). r9 needs REX.B for the high bit.
    std::vector<uint8_t> Brax, Brcx, Br9;
    if (!probe_rax_rcx_r9(mnemonic, 1, "default-64-bit, no REX needed for rax/rcx",
                          2, "REX.B + opcode", Brax, Brcx, Br9, err)) {
        return fail(err);
    }

    // Extract the opcode base from the rax probe (rax low3 = 000, so
    // base = the opcode byte unchanged).
    uint8_t base = Brax[0];

    // Verify rcx: base | 1 (rcx low3 = 001).
    if (Brcx[0] != (base | 0x01)) {
        return failf("`%s`: rcx byte = 0x%02X, expected 0x%02X (base|1)",
            mnemonic, Brcx[0], base | 0x01);
    }
    // Verify r9: REX.B (0x41), then base | 1 (r9 low3 = 001).
    if (Br9[0] != 0x41) {
        return failf("`%s`: r9 byte 0 = 0x%02X, expected 0x41 (REX.B)",
            mnemonic, Br9[0]);
    }
    if (Br9[1] != (base | 0x01)) {
        return failf("`%s`: r9 byte 1 = 0x%02X, expected 0x%02X (base|1)",
            mnemonic, Br9[1], base | 0x01);
    }

    // Populate EncRow.
    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.opcode[0]      = base;
    row.opcode_len     = 1;
    row.reg_in_opcode  = 1;          // low 3 bits of rd packed into opcode
    row.rex_rule       = RexBit::B_rd; // REX.B from rd high bit; no W

    return one_cell(std::move(sub));
}

// ============================================================================
// infer_bswap_r -- `bswap r64` byte-swap GPR
// ============================================================================
//
// Encoding : `REX.W [REX.B] 0F C8+r`. Three bytes for low regs
// (rax..rdi), four bytes for high regs (r8..r15 -- need REX.B).
//
// Three probes :
//   `bswap rax` -> 48 0F C8        (REX.W=0x48, opcode 0F C8+0)
//   `bswap rcx` -> 48 0F C9        (rcx low3 = 001)
//   `bswap r9`  -> 49 0F C9        (REX.W|REX.B = 0x49, low3 = 001)
//
// Differs from PUSH_POP_R only in (a) 2-byte opcode instead of 1, and
// (b) operand width follows instr.size: `bswap rax` (REX.W, 64-bit) vs
// `bswap eax` (no REX.W, 32-bit). The 32-bit form shares the exact opcode
// `0F C8+r`; only REX.W distinguishes it -- so the 64-bit probes below fully
// determine the encoding and the rex_rule uses W_from_size (set REX.W only
// when size==8). The SHA big-endian word-load peephole emits size-4 BSWAP,
// which MUST encode as `bswap eax` -- a mandatory REX.W would 64-bit-swap a
// zero-extended 32-bit word and drop the result to the high half.
InferResult infer_bswap_r(const char* mnemonic) {
    SubInfer sub{};
    std::string err;

    std::vector<uint8_t> Brax, Brcx, Br9;
    if (!probe_rax_rcx_r9(mnemonic, 3, "REX.W + 2-byte opcode",
                          3, "REX.W|REX.B + 2-byte opcode", Brax, Brcx, Br9, err)) {
        return fail(err);
    }

    // Verify rax probe : REX.W=0x48, opcode byte 0 = 0x0F.
    if (Brax[0] != 0x48) {
        return failf("`%s`: rax byte 0 = 0x%02X, expected 0x48 (REX.W)",
            mnemonic, Brax[0]);
    }
    if (Brax[1] != 0x0F) {
        return failf("`%s`: rax byte 1 = 0x%02X, expected 0x0F",
            mnemonic, Brax[1]);
    }
    // Extract opcode base byte from rax probe (rax low3 = 000).
    uint8_t base = Brax[2];

    // Verify rcx probe : same prefix, opcode byte 2 = base|1.
    if (Brcx[0] != 0x48 || Brcx[1] != 0x0F) {
        return failf("`%s`: rcx prefix bytes = 0x%02X 0x%02X, expected 0x48 0x0F",
            mnemonic, Brcx[0], Brcx[1]);
    }
    if (Brcx[2] != (base | 0x01)) {
        return failf("`%s`: rcx byte 2 = 0x%02X, expected 0x%02X (base|1)",
            mnemonic, Brcx[2], base | 0x01);
    }

    // Verify r9 probe : REX.W|REX.B = 0x49, opcode 0F, byte 2 = base|1.
    if (Br9[0] != 0x49) {
        return failf("`%s`: r9 byte 0 = 0x%02X, expected 0x49 (REX.W|REX.B)",
            mnemonic, Br9[0]);
    }
    if (Br9[1] != 0x0F) {
        return failf("`%s`: r9 byte 1 = 0x%02X, expected 0x0F",
            mnemonic, Br9[1]);
    }
    if (Br9[2] != (base | 0x01)) {
        return failf("`%s`: r9 byte 2 = 0x%02X, expected 0x%02X (base|1)",
            mnemonic, Br9[2], base | 0x01);
    }

    // Populate EncRow.
    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.opcode[0]      = 0x0F;
    row.opcode[1]      = base;
    row.opcode_len     = 2;
    row.reg_in_opcode  = 1;          // low 3 bits of rd packed into 2nd opcode byte
    row.rex_rule       = RexBit::W_from_size | RexBit::B_rd;  // REX.W when size==8 (else 32-bit) + REX.B from rd high

    return one_cell(std::move(sub));
}

// ============================================================================
// infer_cmovcc_rr -- conditional move family (16 ops)
// ============================================================================
//
// Encoding : `REX.W [REX.R][REX.B] 0F 4X ModR/M(11, rd.low3, rs1.low3)`
// where X is the 4-bit condition code (cmove=4, cmovne=5, cmovl=C,
// cmovle=E, cmovg=F, cmovge=D, cmovb=2, cmovbe=6, cmova=7, cmovae=3,
// cmovs=8, cmovns=9, cmovo=0, cmovno=1, cmovp=A, cmovnp=B).
//
// Each variant has its own mnemonic ; FASM emits the right opcode bytes
// per mnemonic, prephorm records them as the EncRow. Delegates to
// infer_mixed_rr with prefix=0, expect_rex_w=true.
InferResult infer_cmovcc_rr(const char* mnemonic) {
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0, true, kGpr64, kGpr64Rs, false));
}

// ============================================================================
// infer_pshufd_ri -- packed dword shuffle family (NON-RMW reg-reg-imm8)
// ============================================================================
//
// Encoding : `<prefix> [REX.R][REX.B] 0F <opcode> ModR/M(11, rd.low3,
// rs1.low3) ib`. 5 bytes for low-low XMM operands, 6 for high (REX
// byte). Covers PSHUFD (prefix 0x66), PSHUFLW (0xF2), and PSHUFHW
// (0xF3) -- same shape with different prefix. The infer reads
// whichever prefix FASM emits so the same FasmKind serves all three.
//
// Three probes :
//   `<mn> xmm0, xmm1, 0x12`  -> <prefix> 0F <opc> C1 12
//   `<mn> xmm0, xmm9, 0x12`  -> <prefix> 41 0F <opc> C1 12   (REX.B from rs1.high)
//   `<mn> xmm9, xmm0, 0x12`  -> <prefix> 44 0F <opc> C8 12   (REX.R from rd.high)
// The SSE reg-reg-imm8 shape: `<prefix> [REX] <escape...> <op> ModR/M ib`, three probes as
// above, each compared byte for byte. `escape` is 0F (PSHUF*) or 0F 3A (PALIGNR).
// `any_int_prefix` accepts whichever SSE-int prefix FASM emits (66 / F2 / F3, so one
// FasmKind serves PSHUFD + PSHUFLW + PSHUFHW); otherwise it must be 66. ModR/M for
// `<mn> xmm9, xmm0` = mod=11 / reg=001 (xmm9.low3) / rm=000 (xmm0) = 0xC8.
static InferResult infer_sse_rri(const char* mnemonic, std::vector<uint8_t> escape,
                                 bool any_int_prefix) {
    SubInfer sub{};
    std::string err;

    std::vector<uint8_t> P1, P2, P3;
    if (!fasm_assemble(std::string(mnemonic) + " xmm0, xmm1, 0x12", P1, err)) return fail(err);
    if (!fasm_assemble(std::string(mnemonic) + " xmm0, xmm9, 0x12", P2, err)) return fail(err);
    if (!fasm_assemble(std::string(mnemonic) + " xmm9, xmm0, 0x12", P3, err)) return fail(err);

    const size_t E = escape.size();
    if (P1.size() != E + 4) {
        return failf("`%s` low-low probe : %d bytes, expected %d", mnemonic, (int)P1.size(), (int)(E + 4));
    }
    const uint8_t prefix = P1[0];
    const bool prefix_ok = any_int_prefix ? (prefix == 0x66 || prefix == 0xF2 || prefix == 0xF3)
                                          : prefix == 0x66;
    if (!prefix_ok) {
        return failf("`%s` byte 0 = 0x%02X, expected %s", mnemonic, prefix,
                     any_int_prefix ? "0x66 / 0xF2 / 0xF3 (SSE-int prefix)" : "0x66 (prefix)");
    }
    const uint8_t opcode_byte = P1[1 + E];
    // What each probe must be: the prefix, its REX if any, the escape, the op, ModR/M, 0x12.
    auto expect = [&](int rex, uint8_t modrm) {
        std::vector<uint8_t> v{ prefix };
        if (rex) v.push_back(static_cast<uint8_t>(rex));
        v.insert(v.end(), escape.begin(), escape.end());
        v.push_back(opcode_byte);
        v.push_back(modrm);
        v.push_back(0x12);
        return v;
    };
    struct Check { const char* label; const std::vector<uint8_t>& got; std::vector<uint8_t> want; };
    const Check checks[] = {
        { "low-low",  P1, expect(0,    0xC1) },
        { "low-high", P2, expect(0x41, 0xC1) },   // REX.B from rs1 = xmm9
        { "high-low", P3, expect(0x44, 0xC8) },   // REX.R from rd = xmm9
    };
    for (const Check& c : checks) {
        if (c.got != c.want) {
            return failf("`%s` %s probe : %s expected ; got %s", mnemonic, c.label,
                         hex_bytes(c.want).c_str(), hex_bytes(c.got).c_str());
        }
    }

    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.prefix     = prefix;
    for (size_t i = 0; i < E; ++i) row.opcode[i] = escape[i];
    row.opcode[E]  = opcode_byte;
    row.opcode_len = static_cast<uint8_t>(E + 1);
    row.rex_rule   = RexBit::R_rd | RexBit::B_rs1;  // no REX.W for XMM
    row.has_modrm  = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::RegReg);  // standard reg=rd / rm=rs1
    row.imm_size   = 1;

    return one_cell(std::move(sub));
}

InferResult infer_pshufd_ri(const char* mnemonic) {
    return infer_sse_rri(mnemonic, { 0x0F }, /*any_int_prefix=*/true);
}

// ============================================================================
// infer_palignr_ri -- concatenate-and-shift (RMW reg-reg-imm8, 3-byte opcode)
// ============================================================================
//
// Encoding : `66 [REX.R][REX.B] 0F 3A 0F ModR/M(11, rd.low3, rs1.low3) ib`.
// 6 bytes for low-low XMM operands, 7 for high (REX byte). Same shape
// as PSHUFD_RI plus a 3rd opcode byte.
//
// Three probes :
//   `palignr xmm0, xmm1, 0x12`  -> 66 0F 3A 0F C1 12
//   `palignr xmm0, xmm9, 0x12`  -> 66 41 0F 3A 0F C1 12   (REX.B rs1)
//   `palignr xmm9, xmm0, 0x12`  -> 66 44 0F 3A 0F C8 12   (REX.R rd)
InferResult infer_palignr_ri(const char* mnemonic) {
    return infer_sse_rri(mnemonic, { 0x0F, 0x3A }, /*any_int_prefix=*/false);
}

// ============================================================================
// infer_bmi_vex_3op_rr -- BMI1/2 VEX-encoded 3-op GPR family
// ============================================================================
//
// Encoding : `VEX.LZ.<pp>.0F38.W1 <op> ModR/M(11, rd.low3, rs2.low3)`
// with rs1 in VEX.vvvv. Probes `<mn> rax, rcx, rdx` so :
//   - rd  = rax (reg field of ModR/M = 0)
//   - rs1 = rcx (vvvv = ~1 = 0xE)
//   - rs2 = rdx (rm field of ModR/M = 2)
// The probe is captured via parse_vex (which handles mmmmm 0F38).
// FasmKind BMI_VEX_3OP_RR shares one
// dispatcher entry for all 6 ops ; the per-mnemonic mandatory prefix
// (pp) is read from FASM's emitted VEX bytes, so ANDN (no prefix),
// SHLX (66), SHRX/PDEP (F2), SARX/PEXT (F3) all wire transparently.
InferResult infer_bmi_vex_3op_rr(const char* mnemonic) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    // Use rax/rcx/rdx so the VEX probe captures REX-free encoding ; high
    // GPR support follows the same vex_info -> emit_vex synthesis path.
    VexParsed vp;
    if (!probe_vex(mnemonic, "rax, rcx, rdx", bytes, vp, err)) return fail(err);

    // Two operand conventions among the BMI 3-op family :
    //   - ANDN / PEXT / PDEP : `<mn> dst, src1, src2` -> src1 in vvvv
    //     (vvvv = ~rcx = 0xE), src2 in r/m (rm = rdx = 2).
    //   - SHLX / SHRX / SARX : `<mn> dst, src, count` -> count in vvvv
    //     (vvvv = ~rdx = 0xD), src in r/m (rm = rcx = 1). Intel decided
    //     to put the count in vvvv (the "third operand") so SHLX is a
    //     drop-in replacement for SHL where the count register is named
    //     instead of implicit CL.
    // Both conventions are encoded into vex_info via kVvvvFromRs1 or
    // kVvvvFromRs2 respectively ; emit_vex routes the right Phorm
    // operand into vvvv at byte-emit time.
    bool vvvv_from_rs2;
    if (vp.vvvv_inverted == 0x0E && vp.rm_modrm == 2) {
        vvvv_from_rs2 = false;
    } else if (vp.vvvv_inverted == 0x0D && vp.rm_modrm == 1) {
        vvvv_from_rs2 = true;
    } else {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "`%s` BMI VEX 3-op : unrecognised operand layout (vvvv=0x%X "
            "rm=%u) ; expected vvvv=0xE/rm=2 (ANDN-style) or vvvv=0xD/"
            "rm=1 (SHLX-style)",
            mnemonic, vp.vvvv_inverted, vp.rm_modrm);
        return fail(buf);
    }
    // Verify ModR/M.reg = rax = 0 (the destination, always in reg).
    if (vp.reg_modrm != 0) {
        return failf("`%s` BMI VEX 3-op : ModR/M reg=%u, expected 0 (rax)",
            mnemonic, vp.reg_modrm);
    }
    // Verify mmmmm = 0F38 (vex_info bits 6-7 = 1 after parse_vex's
    // mmmmm-1 storage).
    uint8_t mmmmm_stored = static_cast<uint8_t>(
        (vp.vex_info & Vex::kMmmmmMask) >> Vex::kMmmmmShift);
    if (mmmmm_stored != 1) {
        return failf("`%s` BMI VEX 3-op : mmmmm field = %u (raw mmmmm=%u), expected 1 (0F38)",
            mnemonic, mmmmm_stored, mmmmm_stored + 1);
    }
    // Verify W = 1 (64-bit operand size).
    if ((vp.vex_info & Vex::kW) == 0) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
            "`%s` BMI VEX 3-op : W=0 in probe ; expected W=1 for 64-bit operands",
            mnemonic);
        return fail(buf);
    }

    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS, ModRm::make(ModRm::Mod::RegReg));
    row.vex_info   = vp.vex_info
                   | (vvvv_from_rs2 ? Vex::kVvvvFromRs2 : Vex::kVvvvFromRs1)
                   | Vex::kWFromSize;   // the W=1 probe is the 64-bit width; size 4 is W=0

    return one_cell(std::move(sub));
}

// ============================================================================
// infer_bmi_vex_2op_digit_rr -- BMI1 VEX 2-op GPR with /digit extension
// ============================================================================
//
// Encoding : `VEX.LZ.0F38.W0 <op> /digit` with the DEST in VEX.vvvv and
// the SOURCE in ModR/M.rm ; ModR/M.reg carries the opcode-group /digit.
// 1 Op : BLSR (`F3 /1`). Probes `blsr rax, rcx` so :
//   - rd  = rax (VEX.vvvv = ~0 = 0xF)
//   - rs1 = rcx (ModR/M.rm = 1)
//   - reg = /1  (ModR/M.reg = the group extension, captured, not a reg)
// Same kVvvvFromRd + fixed-/digit shape as the AVX2 shift-imm family
// (infer_sse_shift_imm_ri) minus the imm8. VEX.W (32 vs 64) follows
// instr.size at emit time through Vex::kWFromSize, like the BMI 3-op family,
// so the W=1 probe is only a template.
InferResult infer_bmi_vex_2op_digit_rr(const char* mnemonic) {
    SubInfer sub{};

    std::vector<uint8_t> bytes;
    std::string err;
    VexParsed vp;
    if (!probe_vex(mnemonic, "rax, rcx", bytes, vp, err)) return fail(err);

    // dest rax -> VEX.vvvv (~0 = 0xF) ; src rcx -> ModR/M.rm (= 1).
    if (vp.vvvv_inverted != 0x0F || vp.rm_modrm != 1) {
        char buf[220];
        std::snprintf(buf, sizeof(buf),
            "`%s` BMI VEX 2-op /digit : unexpected layout (vvvv=0x%X rm=%u) ; "
            "expected vvvv=0xF (~rax = dest) / rm=1 (rcx = src)",
            mnemonic, vp.vvvv_inverted, vp.rm_modrm);
        return fail(buf);
    }

    // ModR/M.reg = the captured /digit (BLSR = /1) ; rm holds the source.
    EncRow& row = vex_row(sub, vp, Predicate::ALWAYS,
                          ModRm::make_with_ext(ModRm::Mod::RegReg, vp.reg_modrm));
    // The W=1 probe is the 64-bit width; W follows the operand size (size 4 is W=0).
    row.vex_info   = vp.vex_info | Vex::kVvvvFromRd | Vex::kWFromSize;

    return one_cell(std::move(sub));
}

// ============================================================================
// infer_sse_shift_imm_ri -- SSE2 imm8 shift family
// ============================================================================
//
// Encoding : `66 [REX.B] 0F 7X /digit ib`. 5 bytes for low-reg, 6 for
// high-reg (REX.B). Two probes :
//   `<mn> xmm0, 0x12`  -> 66 0F 7X <ModRM=11/digit/0> 12   (5 bytes)
//   `<mn> xmm9, 0x12`  -> 66 41 0F 7X <ModRM=11/digit/1> 12 (6 bytes)
//
// The /digit + opcode byte are mnemonic-specific (see SSE_SHIFT_IMM_RI
// FasmKind doc for the per-op assignment) ; the probe extracts both
// from FASM's emitted bytes. The encoder treats the GP-operand
// register (Phorm `rd`) as the ModR/M.rm field via kRegFromRs1 + B_rd.
InferResult infer_sse_shift_imm_ri(const char* mnemonic) {
    SubInfer sub{};
    std::string err;

    std::vector<uint8_t> P1, P2;
    if (!fasm_assemble(std::string(mnemonic) + " xmm0, 0x12", P1, err)) return fail(err);
    if (!fasm_assemble(std::string(mnemonic) + " xmm9, 0x12", P2, err)) return fail(err);

    auto die = [&](const char* fmt, int got, int want) -> InferResult {
        return failf(fmt, mnemonic, got, want);
    };

    if (P1.size() != 5) return die("`%s` low-reg probe : %d bytes, expected %d",
                                   (int)P1.size(), 5);
    if (P2.size() != 6) return die("`%s` high-reg probe : %d bytes, expected %d (REX.B)",
                                   (int)P2.size(), 6);

    // Low-reg : 66 0F <opcode_byte> <ModRM> 12.
    if (P1[0] != 0x66) return die("`%s` byte 0 = 0x%02X, expected 0x66 (prefix)",
                                  P1[0], 0x66);
    if (P1[1] != 0x0F) return die("`%s` byte 1 = 0x%02X, expected 0x0F (opcode[0])",
                                  P1[1], 0x0F);
    uint8_t opcode_byte = P1[2];
    if (opcode_byte != 0x71 && opcode_byte != 0x72 && opcode_byte != 0x73) {
        return failf("`%s` opcode[1] = 0x%02X, expected 0x71 / 0x72 / 0x73",
            mnemonic, opcode_byte);
    }
    uint8_t modrm = P1[3];
    // mod = 11 (reg-direct) ; rm = 000 (xmm0) ; reg = digit.
    if ((modrm & 0xC0) != 0xC0) {
        return failf("`%s` low-reg ModR/M = 0x%02X, expected mod=11",
            mnemonic, modrm);
    }
    if ((modrm & 0x07) != 0) {
        return failf("`%s` low-reg ModR/M.rm = %u, expected 0 (xmm0)",
            mnemonic, modrm & 0x07);
    }
    uint8_t digit = (modrm >> 3) & 0x07;
    if (P1[4] != 0x12) return die("`%s` byte 4 = 0x%02X, expected 0x12 (imm8)",
                                  P1[4], 0x12);

    // High-reg : 66 41 0F <opcode_byte> <ModRM=11/digit/001> 12.
    uint8_t expected_modrm_hi = 0xC0 | (digit << 3) | 0x01;  // rm = 001 = xmm9.low3
    if (P2[0] != 0x66 || P2[1] != 0x41 || P2[2] != 0x0F || P2[3] != opcode_byte ||
        P2[4] != expected_modrm_hi || P2[5] != 0x12) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
            "`%s` high-reg probe : 66 41 0F %02X %02X 12 expected ; got "
            "%02X %02X %02X %02X %02X %02X",
            mnemonic, opcode_byte, expected_modrm_hi,
            P2[0], P2[1], P2[2], P2[3], P2[4], P2[5]);
        return fail(buf);
    }

    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.prefix     = 0x66;
    row.opcode[0]  = 0x0F;
    row.opcode[1]  = opcode_byte;
    row.opcode_len = 2;
    // No REX.W ; REX.B from rd's high bit (we route the register through
    // the ModR/M rm field via kRegFromRs1 ; B_rd reads instr.rd's high
    // bit which build_modrm consults when swapped=true).
    row.rex_rule   = RexBit::B_rd;
    row.has_modrm  = true;
    // Extension digit in the reg field ; rd lives in rm field (so swap).
    row.modrm_rule = ModRm::make_with_ext(ModRm::Mod::RegReg, digit) |
                     ModRm::kRegFromRs1;
    row.imm_size   = 1;

    return one_cell(std::move(sub));
}

// ============================================================================
// infer_pmovmskb_r -- packed byte mask extract (GPR <- XMM)
// ============================================================================
//
// Encoding : `66 [REX] 0F D7 ModR/M(11, rd.low3, rs1.low3)`. The GPR
// dest is in the ModR/M REG field (standard reg/r/m form), NOT swapped
// like MOVD_RX. 32-bit dest is plenty for the 16-bit byte-mask result
// (Phorm doesn't surface the 64-bit-dest variant). Delegates to
// infer_mixed_rr with the GPR-32 dest names + XMM source names.
InferResult infer_pmovmskb_r(const char* mnemonic) {
    // 32-bit GPR dest (eax/ecx/r9d). Matches the architectural 32-bit
    // form of pmovmskb ; the 16-bit byte-mask result zero-extends.
    // No swap : standard reg=rd (GPR) / rm=rs1 (XMM).
    return infer_mixed_rr(mixed_rr_config(mnemonic, 0x66, false, kGpr32, kXmmRs, false));
}

// ============================================================================
// infer_indirect_br_r -- CALL r/m64 / JMP r/m64 indirect branch
// ============================================================================
//
// Encoding : `FF /<digit> ModR/M(mod=11, reg=digit, rm=rd.low3)` with
// optional REX.B from rd's high bit. Default 64-bit operand size in
// 64-bit mode -- no REX.W, no 32-bit form.
//
// Three probes : `<mn> rax` (low-low register) / `<mn> rcx` (verify
// rm encoding pattern) / `<mn> r9` (verify REX.B for high registers).
InferResult infer_indirect_br_r(const char* mnemonic) {
    SubInfer sub{};
    std::string err;

    // Layout: [REX?] <opcode> <ModR/M>. Low registers: 2 bytes ; r9: 3.
    std::vector<uint8_t> Brax, Brcx, Br9;
    if (!probe_rax_rcx_r9(mnemonic, 2, "opcode + ModR/M, no REX for low regs",
                          3, "REX.B + opcode + ModR/M", Brax, Brcx, Br9, err)) {
        return fail(err);
    }

    // Opcode + ModR/M layout : Brax[0]=opcode, Brax[1]=ModR/M.
    uint8_t opcode = Brax[0];
    uint8_t modrm_rax = Brax[1];
    uint8_t modrm_rcx = Brcx[1];

    // mod must be 11 (RegReg).
    if (((modrm_rax >> 6) & 0x03) != 0b11) {
        return failf("`%s`: ModR/M mod = %d, expected 11 (RegReg)",
            mnemonic, (modrm_rax >> 6) & 0x03);
    }
    // /digit recovered from the reg field (the same across all probes).
    uint8_t digit = (modrm_rax >> 3) & 0x07;

    // rax low3 = 000 ; rcx low3 = 001. Verify ModR/M.rm tracks rd's low3.
    if ((modrm_rax & 0x07) != 0x00 || (modrm_rcx & 0x07) != 0x01) {
        return failf("`%s`: ModR/M.rm = 0x%02X / 0x%02X for rax / rcx, expected 0 / 1",
            mnemonic, modrm_rax & 0x07, modrm_rcx & 0x07);
    }
    // /digit must be the same in rcx (constant extension).
    if (((modrm_rcx >> 3) & 0x07) != digit) {
        return failf("`%s`: /digit varies between probes (rax=%u, rcx=%u)",
            mnemonic, digit, (modrm_rcx >> 3) & 0x07);
    }
    // Opcode constant across rax / rcx.
    if (Brcx[0] != opcode) {
        return failf("`%s`: opcode varies between rax (0x%02X) and rcx (0x%02X)",
            mnemonic, opcode, Brcx[0]);
    }
    // r9 probe : REX.B (0x41) + opcode + ModR/M with rm=r9.low3=001.
    if (Br9[0] != 0x41) {
        return failf("`%s`: r9 byte 0 = 0x%02X, expected 0x41 (REX.B)",
            mnemonic, Br9[0]);
    }
    if (Br9[1] != opcode) {
        return failf("`%s`: r9 byte 1 = 0x%02X, expected opcode 0x%02X",
            mnemonic, Br9[1], opcode);
    }
    // r9's ModR/M : mod=11, reg=digit, rm=001 (r9.low3).
    uint8_t expected_modrm_r9 =
        static_cast<uint8_t>((0b11u << 6) | (digit << 3) | 0b001u);
    if (Br9[2] != expected_modrm_r9) {
        return failf("`%s`: r9 byte 2 = 0x%02X, expected 0x%02X",
            mnemonic, Br9[2], expected_modrm_r9);
    }

    // Populate EncRow.
    EncRow& row = add_row(sub, Predicate::ALWAYS);
    row.opcode[0]      = opcode;
    row.opcode_len     = 1;
    row.has_modrm      = 1;
    // mod=RegReg + reg_is_extension + digit ; rm = rd.low3 via the
    // kRegFromRs1 flip so rm_src = rd (rs1 is unused).
    row.modrm_rule     = ModRm::make_with_ext(ModRm::Mod::RegReg, digit)
                       | ModRm::kRegFromRs1;
    // REX.B sources from rd's high bit (rd is in ModR/M.rm via the
    // kRegFromRs1 swap). No REX.W (call / jmp default to 64-bit
    // operand size in 64-bit mode).
    row.rex_rule       = RexBit::B_rd;

    return one_cell(std::move(sub));
}

InferResult infer_setcc(const char* mnemonic) {
    // SETcc is structurally a size=1 unary op with a 2-byte opcode
    // and a constant /digit (always 0). Reuse the unary inference at
    // size=1 ; then verify /digit==0 ; then patch the EncRow to
    // record opcode_len=2.
    std::string err;
    SubInfer sub = infer_digit_rd_at_size(digit_config(mnemonic, kGprWidths[0], 0, 0, nullptr), err);
    if (!err.empty()) return fail(err);

    // SETcc has opcode 0x0F 0x9X. infer_digit_rd_at_size derives
    // opcode_len from the ModR/M position, so it should already report
    // opcode_len == 2. Verify the first byte is 0x0F to be safe.
    if (sub.variants[0].opcode_len != 2) {
        return failf("`%s`: opcode_len = %u, expected 2 (0F 9X)",
            mnemonic, sub.variants[0].opcode_len);
    }
    if (sub.variants[0].opcode[0] != 0x0F) {
        return failf("`%s`: opcode[0] = 0x%02X, expected 0x0F",
            mnemonic, sub.variants[0].opcode[0]);
    }
    if ((sub.variants[0].opcode[1] & 0xF0) != 0x90) {
        return failf("`%s`: opcode[1] = 0x%02X, expected 0x9X (SETcc)",
            mnemonic, sub.variants[0].opcode[1]);
    }
    // /digit must be 0 (SETcc encodes cc in opcode, not /digit).
    uint8_t digit = (sub.variants[0].modrm_rule & ModRm::kRegExtMask)
                    >> ModRm::kRegExtShift;
    if (digit != 0) {
        return failf("`%s`: SETcc /digit = %u, expected 0",
            mnemonic, digit);
    }

    return one_cell(std::move(sub));
}

InferResult infer_branch(const char* mnemonic) {
    // Two variants: the short form (`<op> rel8`, Predicate::REL8, taken when the
    // emitter's relaxation says the displacement fits) and the near form
    // (`<op> rel32`, ALWAYS). The displacement values are irrelevant; only the
    // opcode bytes are learned, and MachBuffer::use writes the displacement.
    // The two forms are paired by the ISA, and checked as such: a Jcc is 7X /
    // 0F 8X with one condition nibble, a jmp EB / E9.
    SubInfer sub{};
    sub.size = 0;   // not applicable for branches

    std::string err;
    std::vector<uint8_t> shortBytes;
    const std::string shortSnippet = std::string(mnemonic) + " short $+0x10";
    if (!fasm_assemble(shortSnippet, shortBytes, err)) return fail(err);
    std::vector<uint8_t> nearBytes;
    const std::string nearSnippet = std::string(mnemonic) + " near $+0x100";
    if (!fasm_assemble(nearSnippet, nearBytes, err)) return fail(err);

    const bool isJcc = shortBytes.size() == 2 && (shortBytes[0] & 0xF0) == 0x70 &&
                       nearBytes.size() == 6 && nearBytes[0] == 0x0F &&
                       nearBytes[1] == (0x80 | (shortBytes[0] & 0x0F));
    const bool isJmp = shortBytes.size() == 2 && shortBytes[0] == 0xEB &&
                       nearBytes.size() == 5 && nearBytes[0] == 0xE9;
    if (!isJcc && !isJmp) {
        return failf("`%s`: short form %zu bytes (0x%02X), near form %zu bytes (0x%02X) -- neither "
            "a Jcc (7X / 0F 8X, one cc) nor a jmp (EB / E9)",
            mnemonic, shortBytes.size(), shortBytes.empty() ? 0 : shortBytes[0],
            nearBytes.size(), nearBytes.empty() ? 0 : nearBytes[0]);
    }

    // No prefix, no REX, no ModR/M, no imm, no disp in either row: the
    // dispatcher emits only the opcode bytes.
    EncRow& shortRow = add_row(sub, Predicate::REL8);
    shortRow.opcode[0]  = shortBytes[0];
    shortRow.opcode_len = 1;

    EncRow& nearRow = add_row(sub, Predicate::ALWAYS);
    nearRow.opcode_len = static_cast<uint8_t>(nearBytes.size() - 4);
    for (uint8_t i = 0; i < nearRow.opcode_len; ++i) nearRow.opcode[i] = nearBytes[i];

    // No probes recorded for self-check : we'd need to simulate the
    // emitter's label use to compare bytes with FASM's bytes (which
    // include the displacement). The pairing check above is the
    // meaningful invariant.

    return one_cell(std::move(sub));
}

// One /digit cell per GPR width, each probed with `config_at(width)`.
template <class ConfigAt>
static InferResult infer_digit_rd_by_size(ConfigAt config_at) {
    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (const GprWidth& w : kGprWidths) {
        std::string err;
        SubInfer sub = infer_digit_rd_at_size(config_at(w), err);
        if (!err.empty()) return fail(err);
        r.subs.push_back(std::move(sub));
    }
    return r;
}

// The FULL-width RI probe at `w`. At size 1 the only imm form is imm8, and any value in
// [0, 255] works; sizes 2/4/8 use 0x100 (past 127, so FASM cannot take the imm8
// sign-extension shortcut) in an imm16 / imm32.
static InferDigitConfig ri_full_config(const char* mnemonic, const GprWidth& w) {
    if (w.size == 1) return digit_config(mnemonic, w, 0x42, 1, nullptr);
    return digit_config(mnemonic, w, 0x0100, w.size == 2 ? 2 : 4, nullptr);
}

InferResult infer_unary_by_size(const char* mnemonic) {
    return infer_digit_rd_by_size(
        [&](const GprWidth& w) { return digit_config(mnemonic, w, 0, 0, nullptr); });
}

InferResult infer_shift_by_size(const char* mnemonic) {
    // `<mn> <rd>, cl` -- the count is always CL, whatever the operand width.
    return infer_digit_rd_by_size(
        [&](const GprWidth& w) { return digit_config(mnemonic, w, 0, 0, ", cl"); });
}

InferResult infer_ri_by_size(const char* mnemonic) {
    return infer_digit_rd_by_size(
        [&](const GprWidth& w) { return ri_full_config(mnemonic, w); });
}

// Group 1 RI Ops (ADD/ADC/SUB/AND/OR/XOR/CMP) -- same as `infer_ri_by_size`
// but with shorter forms walked first, the full form the ALWAYS fallback:
//   IMM_FITS_I8 (sizes 2/4/8) : 0x83 sign-extended imm8, 3 or 4 bytes
//   RD_IS_ACC   (every size)  : the accumulator form (04/05, 2C/2D, ...),
//                               one byte shorter than the full form
// The imm8 form comes first: for an imm that fits it is never longer.
//
// Size=1 has only the imm8 form (no 0x83 shortform), so its cell is
// [RD_IS_ACC, ALWAYS].
//
// Ops NOT in Group 1 (TEST_RI is Group 3, opcode F6/F7) DO NOT have a
// 0x83 sibling and must use `RI_BY_SIZE` (single-variant) instead.
InferResult infer_ri_by_size_group1(const char* mnemonic) {
    const char* const accs[] = { "al", "ax", "eax", "rax" };

    InferResult r;
    r.ok = true;
    r.subs.reserve(4);
    for (size_t i = 0; i < 4; ++i) {
        const InferDigitConfig full = ri_full_config(mnemonic, kGprWidths[i]);
        std::string err;
        SubInfer sub = infer_digit_rd_at_size(full, err);
        if (!err.empty()) return fail(err);
        // Prepend the accumulator form, then (sizes 2/4/8) the IMM_FITS_I8 form ahead
        // of it, so the cell reads most-specific-first. Each probe re-encodes through
        // the variant that produced it.
        const uint8_t accIdx = (i >= 1) ? 1 : 0;
        for (auto& pr : sub.probes) pr.variant_idx = static_cast<uint8_t>(accIdx + 1);
        SubInfer acc = infer_ri_accumulator(full, accs[i], err);
        if (!err.empty()) {
            return fail("`" + std::string(mnemonic) + "` size=" +
                        std::to_string(full.size) + " accumulator probe failed : " + err);
        }
        for (auto& pr : acc.probes) pr.variant_idx = accIdx;
        sub.variants.insert(sub.variants.begin(), acc.variants[0]);
        sub.probes.insert(sub.probes.begin(), acc.probes.begin(), acc.probes.end());
        if (i >= 1) {
            // The imm8 short form (0x83): sizes 2/4/8 only, size 1 has none.
            SubInfer s = infer_digit_rd_at_size(
                digit_config(mnemonic, kGprWidths[i], /*imm=*/0x05, /*imm_width=*/1, nullptr), err);
            if (!err.empty()) {
                return fail("`" + std::string(mnemonic) +
                            "` size=" + std::to_string(full.size) +
                            " imm8 shortform probe failed : " + err);
            }
            s.variants[0].predicate = Predicate::IMM_FITS_I8;
            for (auto& pr : s.probes) pr.variant_idx = 0;
            sub.variants.insert(sub.variants.begin(), s.variants[0]);
            sub.probes.insert(sub.probes.begin(),
                              s.probes.begin(), s.probes.end());
        }
        r.subs.push_back(std::move(sub));
    }
    return r;
}

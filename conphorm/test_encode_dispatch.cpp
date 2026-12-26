// Encoder dispatcher unit tests (self-emitter).
//
// Tests `encode_row()` (the dispatcher's inner loop, exposed for
// testing) by constructing hand-built EncRows + Instructions and
// asserting the bytes the dispatcher emits via MachBuffer.
//
// `encode()` (the table-driven entry) is tested for its short-circuit
// on EncKind::NONE.
//
// See `inphorm/encode_dispatch.{h,cpp}`.

#include <inphorm/enc_table.h>
#include <inphorm/encode_dispatch.h>
#include <inphorm/instr_format.h>   // formatInstr: the EVEX listing
#include <inphorm/instr_table.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/x64_regs.h>

#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <conphorm/catch.hpp>

#include <cstdint>
#include <vector>

namespace {

std::vector<uint8_t> bytes_of(const MachBuffer& mb) {
    return std::vector<uint8_t>(mb.data(), mb.data() + mb.size());
}

std::vector<uint8_t> expect(std::initializer_list<uint8_t> bs) {
    return std::vector<uint8_t>(bs);
}

EncoderInstruction make_instr(Op op) {
    EncoderInstruction i;
    i.op = op;
    i.rd = NO_REG;
    i.rs1 = NO_REG;
    i.rs2 = NO_REG;
    i.size = 8;
    return i;
}

} // namespace

// Emits `i`, REQUIRING the encoder to take it, its bytes to be `want`, and the size
// predictor to agree with what was emitted (predict/emit lockstep).
static void requireEmits(const EncoderInstruction& i, const std::vector<uint8_t>& want) {
    MachBuffer mb;
    REQUIRE(emit_instr(i, mb));
    REQUIRE(bytes_of(mb) == want);
    REQUIRE(instr_emit_size(i) == mb.size());
}

// The `XOR r64, r/m64` row (33 /r, REX.W) at mod=11, encoding `xor rd, rs1`.
static std::vector<uint8_t> xorRegRegBytes(int rd, int rs1) {
    EncRow row = {};
    row.opcode[0] = 0x33;
    row.opcode_len = 1;
    row.rex_rule = RexBit::W | RexBit::R_rd | RexBit::B_rs1;
    row.has_modrm = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::RegReg);

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::XOR_RR);
    i.rd  = physGpr(rd);
    i.rs1 = physGpr(rs1);
    encode_row(row, i, mb, MemBasePos::None);
    return bytes_of(mb);
}

// ===========================================================================
// Pseudo-op short-circuit
// ===========================================================================

TEST_CASE("encode: NONE-kind Op emits zero bytes", "[encode_dispatch]") {
    // NOP is a NONE-kind Op: `encode()` must return without touching
    // MachBuffer.
    MachBuffer mb;
    EncoderInstruction i = make_instr(OpRegistry::NOP);
    encode(i, mb);
    REQUIRE(mb.cursor() == 0);
}

TEST_CASE("encode: UNSUPPORTED-fasm Ops short-circuit to zero bytes",
          "[encode_dispatch]") {
    // Ops whose kInstrTable row has `fasm_kind == UNSUPPORTED` get
    // kEncTable[op].kind == NONE in the generated table, and the
    // dispatcher must emit no bytes for them. (Ops that DO have a
    // prephorm-inferred row will emit -- those are covered by the
    // round-trip via prephorm.exe's self-check, not here.)
    MachBuffer mb;
    for (size_t i = 0; i < static_cast<size_t>(Op::NUM_OPS); ++i) {
        if (kInstrTable[i].fasm_kind != InstrDesc::FasmKind::UNSUPPORTED) {
            continue;
        }
        EncoderInstruction instr = make_instr(static_cast<Op>(i));
        encode(instr, mb);
    }
    REQUIRE(mb.cursor() == 0);
}

// ===========================================================================
// encode_row — REX, ModR/M, opcode, displacement, immediate
// ===========================================================================

TEST_CASE("encode_row: bare opcode, no REX, no ModR/M -- `ret`",
          "[encode_dispatch]") {
    // `ret` is the canonical 1-byte op with nothing else: opcode=C3,
    // no prefix, no REX, no ModR/M, no disp/imm.
    EncRow row = {};
    row.opcode[0] = 0xC3;
    row.opcode_len = 1;

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::X86_RET);
    encode_row(row, i, mb, MemBasePos::None);
    REQUIRE(bytes_of(mb) == expect({ 0xC3 }));
}

TEST_CASE("encode_row: mandatory prefix byte emitted first",
          "[encode_dispatch]") {
    // `0x66` operand-size prefix in front of an opcode byte.
    EncRow row = {};
    row.prefix = 0x66;
    row.opcode[0] = 0x90;
    row.opcode_len = 1;

    MachBuffer mb;
    encode_row(row, make_instr(OpRegistry::NOP), mb, MemBasePos::None);
    REQUIRE(bytes_of(mb) == expect({ 0x66, 0x90 }));
}

TEST_CASE("encode_row: REX.W fixed -- `xor rax, rax` with mod=11/reg=rax/rm=rax",
          "[encode_dispatch]") {
    // Hand-encode `xor rax, rax`: 48 33 C0
    //   48 = REX.W
    //   33 = opcode (XOR r64, r/m64)
    //   C0 = ModR/M (mod=11, reg=rax(0), rm=rax(0))
    REQUIRE(xorRegRegBytes(x64::RAX, x64::RAX) == expect({ 0x48, 0x33, 0xC0 }));
}

TEST_CASE("encode_row: REX.W + REX.R for upper-bank rd -- `xor r9, rax`",
          "[encode_dispatch]") {
    // r9 = physreg 9 -> upper bit set -> REX.R = 1
    // REX byte: 0100 1100 = 0x4C  (W=1, R=1, X=0, B=0)
    // ModR/M:   11 001 000 = 0xC8 (mod=11, reg=r9 low=001, rm=rax=000)
    REQUIRE(xorRegRegBytes(x64::R9, x64::RAX) == expect({ 0x4C, 0x33, 0xC8 }));
}

TEST_CASE("encode_row: REX omitted when no rule bit fires and Force is not set",
          "[encode_dispatch]") {
    // ADD eax, ecx -- 32-bit, no upper-bank regs, no REX.
    //   01 C8     (ADD r/m32, r32 with mod=11/reg=ecx/rm=eax)
    EncRow row = {};
    row.opcode[0] = 0x01;
    row.opcode_len = 1;
    row.rex_rule = RexBit::R_rd | RexBit::B_rs1;   // no W, no Force
    row.has_modrm = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::RegReg);

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::ADD_RR);
    i.rd  = physGpr(x64::RAX);
    i.rs1 = physGpr(x64::RCX);
    i.size = 4;
    encode_row(row, i, mb, MemBasePos::None);
    // No REX byte; opcode 0x01; the reg field is rd (rax low 3 bits = 0),
    // the rm field rs1 (rcx low 3 bits = 1): ModR/M = 11 000 001 = 0xC1.
    REQUIRE(bytes_of(mb) == expect({ 0x01, 0xC1 }));
}

TEST_CASE("encode_row: REX.W from size -- size=8 yields W=1, size=4 yields no REX",
          "[encode_dispatch]") {
    EncRow row = {};
    row.opcode[0] = 0x01;
    row.opcode_len = 1;
    row.rex_rule = RexBit::W_from_size | RexBit::R_rd | RexBit::B_rs1;
    row.has_modrm = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::RegReg);

    EncoderInstruction i = make_instr(Op::ADD_RR);
    i.rd  = physGpr(x64::RAX);
    i.rs1 = physGpr(x64::RAX);

    // size=8: REX = 0x48 (W=1, R=0, X=0, B=0)
    MachBuffer mb8;
    i.size = 8;
    encode_row(row, i, mb8, MemBasePos::None);
    REQUIRE(bytes_of(mb8) == expect({ 0x48, 0x01, 0xC0 }));

    // size=4: no REX byte
    MachBuffer mb4;
    i.size = 4;
    encode_row(row, i, mb4, MemBasePos::None);
    REQUIRE(bytes_of(mb4) == expect({ 0x01, 0xC0 }));
}

TEST_CASE("encode_row: ModR/M extension /digit goes into reg field",
          "[encode_dispatch]") {
    // `add rax, 0x42` uses the /0 extension form:
    //   48 83 C0 42
    //     48 = REX.W
    //     83 = opcode (ADD r/m64, imm8 sign-extended)
    //     C0 = ModR/M (mod=11, reg=/0, rm=rax)
    //     42 = imm8
    EncRow row = {};
    row.opcode[0] = 0x83;
    row.opcode_len = 1;
    row.rex_rule = RexBit::W | RexBit::B_rs1;
    row.has_modrm = true;
    row.modrm_rule = ModRm::make_with_ext(ModRm::Mod::RegReg, /*digit=*/0);
    row.imm_size = 1;

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::ADD_RI);
    i.rs1 = physGpr(x64::RAX);
    i.imm = 0x42;
    encode_row(row, i, mb, MemBasePos::None);
    REQUIRE(bytes_of(mb) == expect({ 0x48, 0x83, 0xC0, 0x42 }));
}

TEST_CASE("encode_row: reg_in_opcode packs rd into last opcode byte",
          "[encode_dispatch]") {
    // `mov rcx, imm64`:
    //   48 B9 <8 bytes imm>
    //     48 = REX.W
    //     B9 = opcode 0xB8 + rcx_low(1)
    //     ...
    EncRow row = {};
    row.opcode[0] = 0xB8;
    row.opcode_len = 1;
    row.reg_in_opcode = 1;
    row.rex_rule = RexBit::W | RexBit::B_rs1;  // rd's upper bit feeds REX.B
                                                // for the reg-in-opcode family.
                                                // Hand-coded for the test;
                                                // prephorm-generated rows
                                                // get this via diff inference.
    row.imm_size = 8;

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::MOV_RI);
    i.rd = physGpr(x64::RCX);
    i.rs1 = physGpr(x64::RCX);  // for the REX.B from rs1 test
    i.imm = 0x1122334455667788LL;
    encode_row(row, i, mb, MemBasePos::None);
    REQUIRE(bytes_of(mb) == expect({
        0x48, 0xB9,
        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11
    }));
}

TEST_CASE("encode_row: memory operand with disp8 -- `mov rcx, [rax+0x10]`",
          "[encode_dispatch]") {
    // 48 8B 48 10
    //   48 = REX.W
    //   8B = opcode (MOV r64, r/m64)
    //   48 = ModR/M (mod=01 reg=rcx(1) rm=rax(0)) = 01 001 000
    //   10 = disp8
    EncRow row = {};
    row.opcode[0] = 0x8B;
    row.opcode_len = 1;
    row.rex_rule = RexBit::W | RexBit::R_rd | RexBit::B_rs1;
    row.has_modrm = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::MemDisp8);
    row.disp_size = 1;

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::MOV_RM);
    i.rd  = physGpr(x64::RCX);
    i.rs1 = physGpr(x64::RAX);
    i.disp = 0x10;
    encode_row(row, i, mb, MemBasePos::None);
    REQUIRE(bytes_of(mb) == expect({ 0x48, 0x8B, 0x48, 0x10 }));
}

TEST_CASE("encode_row: disp32 emits 4 little-endian bytes", "[encode_dispatch]") {
    EncRow row = {};
    row.opcode[0] = 0x8B;
    row.opcode_len = 1;
    row.rex_rule = RexBit::W | RexBit::R_rd | RexBit::B_rs1;
    row.has_modrm = true;
    row.modrm_rule = ModRm::make(ModRm::Mod::MemDisp32);
    row.disp_size = 4;

    MachBuffer mb;
    EncoderInstruction i = make_instr(Op::MOV_RM);
    i.rd  = physGpr(x64::RCX);
    i.rs1 = physGpr(x64::RAX);
    i.disp = 0x12345678;
    encode_row(row, i, mb, MemBasePos::None);
    // 48 8B 88 78 56 34 12
    REQUIRE(bytes_of(mb) == expect({
        0x48, 0x8B, 0x88, 0x78, 0x56, 0x34, 0x12
    }));
}

TEST_CASE("encode_row: Force emits REX even when no other bit fires",
          "[encode_dispatch]") {
    // Used when accessing low-byte of SPL/BPL/SIL/DIL (the high-half
    // bytes that REX-less encoding can't address).
    EncRow row = {};
    row.opcode[0] = 0x90;
    row.opcode_len = 1;
    row.rex_rule = RexBit::Force;  // no W, no R/X/B from operands

    MachBuffer mb;
    EncoderInstruction i = make_instr(OpRegistry::NOP);
    encode_row(row, i, mb, MemBasePos::None);
    // REX = 0x40 (just the high-nibble marker, no other bits)
    REQUIRE(bytes_of(mb) == expect({ 0x40, 0x90 }));
}

// ===========================================================================
// SETcc byte-register REX (regression: `sete dil` must not become `sete bh`)
// ===========================================================================

TEST_CASE("emit_instr: SETcc forces the mandatory REX for spl/bpl/sil/dil",
          "[encode_dispatch][setcc]") {
    // A SETcc IR instruction carries its zero-extended RESULT width in `size`
    // (here 8, the width emit_setcc_with_zext passes), NOT 1. emit_instr must
    // still force the size=1 encoding so build_rex emits the REX that makes a
    // low-byte operand decode as spl/bpl/sil/dil rather than the legacy high
    // byte ah/ch/dh/bh. Without it `sete dil` emits `0F 94 C7` == `sete bh`,
    // writing the flag into rbx's high byte.
    //
    // Exact-byte pin for SETE (opcode 0x94); the follow-up case walks every
    // SETCC_ZEXT op for the dil REX force.
    struct Case { int8_t reg; std::vector<uint8_t> bytes; };
    const Case cases[] = {
        { x64::RAX, { 0x0F, 0x94, 0xC0 } },        // low bank, no REX
        { x64::RBX, { 0x0F, 0x94, 0xC3 } },        // low bank, no REX
        { x64::RSP, { 0x40, 0x0F, 0x94, 0xC4 } },  // spl -> mandatory REX
        { x64::RBP, { 0x40, 0x0F, 0x94, 0xC5 } },  // bpl -> mandatory REX
        { x64::RSI, { 0x40, 0x0F, 0x94, 0xC6 } },  // sil -> mandatory REX
        { x64::RDI, { 0x40, 0x0F, 0x94, 0xC7 } },  // dil -> mandatory REX
        { x64::R8,  { 0x41, 0x0F, 0x94, 0xC0 } },  // r8b -> REX.B
        { x64::R12, { 0x41, 0x0F, 0x94, 0xC4 } },  // r12b -> REX.B
    };
    for (const Case& c : cases) {
        EncoderInstruction i = make_instr(Op::SETE_R);
        i.rd = physGpr(c.reg);
        i.size = 8;                 // the width the SETcc IR carries
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(bytes_of(mb) == c.bytes);
    }
}

TEST_CASE("emit_instr: every SETCC_ZEXT op forces REX for dil at size=8",
          "[encode_dispatch][setcc][encoder_matrix]") {
    // Here because prephorm cannot call emit_instr (needs inphorm kEncTable).
    // Walk every SETCC_ZEXT op; production size=8 into dil must emit
    // `40 0F 9X C7`, never bare `0F 9X C7` (= set* bh).
    size_t seen = 0;
    for (size_t oi = 0; oi < kInstrTableSize; ++oi) {
        const InstrDesc& d = kInstrTable[oi];
        if (d.self_emit_kind != SelfEmitKind::SETCC_ZEXT) continue;
        ++seen;
        EncoderInstruction i = make_instr(d.op);
        i.rd = physGpr(x64::RDI);
        i.size = 8;
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        auto got = bytes_of(mb);
        REQUIRE(got.size() == 4);
        CHECK(got[0] == 0x40);   // mandatory REX
        CHECK(got[1] == 0x0F);
        CHECK((got[2] & 0xF0) == 0x90);
        CHECK(got[3] == 0xC7);   // mod=11 reg=/0 rm=rdi
    }
    REQUIRE(seen >= 10);  // SETE/NE/L/LE/G/GE/B/BE/A/AE
}

// ===========================================================================
// MOVX_RM (emit_instr must emit MOVZX/MOVSX/MOVSXD from its table cells)
// ===========================================================================

namespace {

EncoderInstruction make_movx_rm(uint8_t size, bool is_signed, VReg rd, VReg base,
                         int32_t disp) {
    EncoderInstruction i = make_instr(Op::MOVX_RM);
    i.rd = rd;
    i.rs1 = base;
    i.rs2 = NO_REG;
    i.size = size;
    i.disp = disp;
    if (is_signed) i.flags |= FLAG_SIGNED;
    return i;
}

} // namespace

TEST_CASE("emit_instr: MOVX_RM emits MOVZX/MOVSX/MOVSXD (not plain MOV)",
          "[encode_dispatch][movx][encoder_matrix]") {
    // MOVX_RM is (size, FLAG_SIGNED)-indexed like MOVX_RR; a plain `mov`
    // (8A/8B) here would leave garbage upper bits.
    //
    // What this pins is the OPCODE (0F B6/B7/BE/BF, 63, and 8B for the 4-byte
    // unsigned cell) and the displacement form: disp==0 is mod=00 with NO
    // displacement bytes and a small disp is mod=01 + disp8. Worth 4 bytes on
    // every zero-disp extending load (enough to push strfind's inner loop over
    // a 32-byte instruction-fetch boundary).
    //
    // mod=00 is illegal when the base's low 3 bits are 101 (rbp/r13) — that
    // means "no base" — so those must stay disp8. rsp/r12 (low3 100) are fine
    // at mod=00 but still need the SIB escape, covered below.
    struct Case {
        const char* name;
        uint8_t size;
        bool is_signed;
        VReg rd;
        VReg base;
        int32_t disp;
        std::vector<uint8_t> bytes;
    };
    const Case cases[] = {
        // movzx rax, byte [rcx] — disp 0 -> mod=00, rm=001, no disp bytes
        { "movzx_r64_byte", 1, false, physGpr(x64::RAX),
          physGpr(x64::RCX), 0,
          { 0x48, 0x0F, 0xB6, 0x01 } },
        // movsx rax, byte [rcx]
        { "movsx_r64_byte", 1, true, physGpr(x64::RAX),
          physGpr(x64::RCX), 0,
          { 0x48, 0x0F, 0xBE, 0x01 } },
        // movzx rax, word [rcx]
        { "movzx_r64_word", 2, false, physGpr(x64::RAX),
          physGpr(x64::RCX), 0,
          { 0x48, 0x0F, 0xB7, 0x01 } },
        // movsx rax, word [rcx]
        { "movsx_r64_word", 2, true, physGpr(x64::RAX),
          physGpr(x64::RCX), 0,
          { 0x48, 0x0F, 0xBF, 0x01 } },
        // movsxd rax, dword [rcx]
        { "movsxd_r64_dword", 4, true, physGpr(x64::RAX),
          physGpr(x64::RCX), 0,
          { 0x48, 0x63, 0x01 } },
        // mov eax, dword [rcx] -- the 4-byte unsigned cell: mov r32 zero-extends
        { "mov_r32_dword", 4, false, physGpr(x64::RAX),
          physGpr(x64::RCX), 0,
          { 0x8B, 0x01 } },
        // movzx rdi, byte [rsi+0x10] — disp fits i8 -> mod=01 + one disp byte
        { "movzx_rdi_rsi_disp", 1, false, physGpr(x64::RDI),
          physGpr(x64::RSI), 0x10,
          { 0x48, 0x0F, 0xB6, 0x7E, 0x10 } },
        // movzx rdi, byte [rsi+0x1000] — too big for disp8 -> mod=10 + disp32
        { "movzx_rdi_rsi_disp32", 1, false, physGpr(x64::RDI),
          physGpr(x64::RSI), 0x1000,
          { 0x48, 0x0F, 0xB6, 0xBE, 0x00, 0x10, 0x00, 0x00 } },
        // movzx rax, byte [rbp] — base low3 == 101, so mod=00 is ILLEGAL
        // (it means "no base"); must fall back to mod=01 + disp8 of 0.
        { "movzx_rax_rbp_disp8", 1, false, physGpr(x64::RAX),
          physGpr(x64::RBP), 0,
          { 0x48, 0x0F, 0xB6, 0x45, 0x00 } },
        // movzx r8, byte [r9] — REX.R + REX.B
        { "movzx_r8_r9", 1, false, physGpr(x64::R8),
          physGpr(x64::R9), 0,
          { 0x4D, 0x0F, 0xB6, 0x01 } },
        // movzx rax, byte [rsp] — mandatory SIB (rm=100), still mod=00
        { "movzx_rax_rsp_sib", 1, false, physGpr(x64::RAX),
          physGpr(x64::RSP), 0,
          { 0x48, 0x0F, 0xB6, 0x04, 0x24 } },
        // movzx rax, byte [r12] — REX.B + SIB
        { "movzx_rax_r12_sib", 1, false, physGpr(x64::RAX),
          physGpr(x64::R12), 0,
          { 0x49, 0x0F, 0xB6, 0x04, 0x24 } },
    };
    for (const Case& c : cases) {
        INFO(c.name);
        EncoderInstruction i = make_movx_rm(c.size, c.is_signed, c.rd, c.base, c.disp);
        requireEmits(i, c.bytes);
    }
}

TEST_CASE("emit_instr: MOV_RM stays plain (no silent extend); MOVX_RM extends",
          "[encode_dispatch][movx]") {
    // Pins the MOV/MOVX split: size=1 load through MOV_RM must NOT emit
    // MOVZX; MOVX_RM must. Same operands, different ops.
    EncoderInstruction plain = make_instr(Op::MOV_RM);
    plain.rd = physGpr(x64::RAX);
    plain.rs1 = physGpr(x64::RCX);
    plain.size = 1;
    plain.disp = 0;
    MachBuffer mb_plain;
    REQUIRE(emit_instr(plain, mb_plain));
    auto plain_bytes = bytes_of(mb_plain);
    // Plain byte load is 8A (mov r8, r/m8), not 0F B6.
    REQUIRE(plain_bytes.size() >= 2);
    bool looks_like_movzx = plain_bytes.size() >= 3
        && plain_bytes[0] == 0x48 && plain_bytes[1] == 0x0F
        && plain_bytes[2] == 0xB6;
    REQUIRE_FALSE(looks_like_movzx);

    EncoderInstruction ext = make_movx_rm(1, false, physGpr(x64::RAX),
                                   physGpr(x64::RCX), 0);
    MachBuffer mb_ext;
    REQUIRE(emit_instr(ext, mb_ext));
    auto ext_bytes = bytes_of(mb_ext);
    REQUIRE(ext_bytes == expect({
        0x48, 0x0F, 0xB6, 0x01     // mod=00 [rcx], no displacement bytes
    }));
    REQUIRE(plain_bytes != ext_bytes);
}

// ===========================================================================
// RIP-relative operand (emit_rip_label)
// ===========================================================================

TEST_CASE("emit_rip_label: a RIP operand encodes through the op's own row",
          "[encode_dispatch][rip]") {
    // mod=00 + rm=101 with a disp32 that finalize() patches to the label, relative
    // to the END of the instruction (the context-switch stub's lea, the FP-constant
    // ops).
    SECTION("lea rax, [rip -> label]") {
        EncoderInstruction lea = make_instr(Op::LEA_R);
        lea.rd = physGpr(x64::RAX);
        lea.ripRelative = true;
        MachBuffer mb;
        LabelId target = mb.label();
        REQUIRE(emit_rip_label(lea, target, mb));
        REQUIRE(instr_emit_size(lea) == mb.size());
        mb.emit_u8(0x90); mb.emit_u8(0x90); mb.emit_u8(0x90);
        mb.bind(target);
        mb.finalize();
        REQUIRE(bytes_of(mb) == expect({ 0x48, 0x8D, 0x05, 0x03, 0x00, 0x00, 0x00,
                                         0x90, 0x90, 0x90 }));
    }
    SECTION("addsd xmm9, [rip -> label] -- REX.R, no REX.B") {
        EncoderInstruction add = make_instr(Op::ADDSD_RM);
        add.rd  = physVec(9);
        add.rs1 = physVec(9);
        add.ripRelative = true;
        MachBuffer mb;
        LabelId target = mb.label();
        mb.bind(target);            // a backward reference: rel32 = -(length)
        REQUIRE(emit_rip_label(add, target, mb));
        REQUIRE(instr_emit_size(add) == mb.size());
        mb.finalize();
        REQUIRE(bytes_of(mb) == expect({ 0xF2, 0x44, 0x0F, 0x58, 0x0D,
                                         0xF7, 0xFF, 0xFF, 0xFF }));
    }
    SECTION("a base register is not a RIP operand") {
        EncoderInstruction lea = make_instr(Op::LEA_R);
        lea.rd  = physGpr(x64::RAX);
        lea.rs1 = physGpr(x64::RCX);
        lea.ripRelative = true;
        MachBuffer mb;
        LabelId target = mb.label();
        REQUIRE_THROWS(emit_rip_label(lea, target, mb));
    }
}

// ===========================================================================
// Branch rows: the rel8 Jcc and the direct call
// ===========================================================================

TEST_CASE("emit_instr: a Jcc takes its short row when rel8, its near row otherwise",
          "[encode_dispatch][branch]") {
    SECTION("je rel8") {
        EncoderInstruction je = make_instr(Op::X86_JE);
        je.rel8 = true;
        MachBuffer mb;
        LabelId target = mb.label();
        REQUIRE(emit_instr(je, mb));
        mb.use(target, RelKind::Rel8);
        mb.emit_u8(0x90);
        mb.bind(target);
        mb.finalize();
        REQUIRE(bytes_of(mb) == expect({ 0x74, 0x01, 0x90 }));
    }
    SECTION("jns rel32") {
        EncoderInstruction jns = make_instr(Op::X86_JNS);
        MachBuffer mb;
        REQUIRE(emit_instr(jns, mb));
        REQUIRE(bytes_of(mb) == expect({ 0x0F, 0x89 }));
    }
    SECTION("jmp rel8 and rel32") {
        EncoderInstruction jmp = make_instr(Op::X86_JMP);
        jmp.rel8 = true;
        MachBuffer mbShort;
        REQUIRE(emit_instr(jmp, mbShort));
        REQUIRE(bytes_of(mbShort) == expect({ 0xEB }));
        jmp.rel8 = false;
        MachBuffer mbNear;
        REQUIRE(emit_instr(jmp, mbNear));
        REQUIRE(bytes_of(mbNear) == expect({ 0xE9 }));
    }
    SECTION("rel8 on an op with no short form throws") {
        EncoderInstruction call = make_instr(Op::CALL_REL32);
        call.rel8 = true;
        MachBuffer mb;
        REQUIRE_THROWS(emit_instr(call, mb));
    }
}

TEST_CASE("emit_instr: group-1 RI on the accumulator takes its short form",
          "[encode_dispatch][branch]") {
    // imm8 first (never longer), then the accumulator form (no ModR/M), then the full
    // /digit form -- the bytes gcc, clang and FASM write.
    struct Case { const char* name; Op op; uint8_t size; VReg rd; int64_t imm;
                  std::vector<uint8_t> bytes; };
    const VReg rax = physGpr(x64::RAX);
    const VReg rcx = physGpr(x64::RCX);
    const Case cases[] = {
        { "sub rax, 4096",  Op::SUB_RI, 8, rax, 4096, { 0x48, 0x2D, 0x00, 0x10, 0x00, 0x00 } },
        { "sub rax, 5",     Op::SUB_RI, 8, rax, 5,    { 0x48, 0x83, 0xE8, 0x05 } },
        { "sub rcx, 4096",  Op::SUB_RI, 8, rcx, 4096, { 0x48, 0x81, 0xE9, 0x00, 0x10, 0x00, 0x00 } },
        { "cmp eax, 1000",  Op::CMP_RI, 4, rax, 1000, { 0x3D, 0xE8, 0x03, 0x00, 0x00 } },
        { "add ax, 1000",   Op::ADD_RI, 2, rax, 1000, { 0x66, 0x05, 0xE8, 0x03 } },
        { "and al, 0x7f",   Op::AND_RI, 1, rax, 0x7F, { 0x24, 0x7F } },
    };
    for (const Case& c : cases) {
        INFO(c.name);
        EncoderInstruction i = make_instr(c.op);
        i.rd = c.rd;
        i.rs1 = c.rd;
        i.size = c.size;
        i.imm = c.imm;
        requireEmits(i, c.bytes);
    }
}

TEST_CASE("emit_instr: CALL_REL32 is E8, its rel32 a placeholder in its record",
          "[encode_dispatch][branch]") {
    EncoderInstruction call = make_instr(Op::CALL_REL32);
    MachBuffer mb;
    mb.set_logging(true);
    REQUIRE(emit_instr(call, mb));
    mb.emit_rel32_placeholder();
    REQUIRE(bytes_of(mb) == expect({ 0xE8, 0x00, 0x00, 0x00, 0x00 }));
    REQUIRE(mb.records().size() == 1);
    REQUIRE(mb.records()[0].length == 5);
    REQUIRE_FALSE(mb.first_gap().found);
}

TEST_CASE("emit_instr: MOVX_RM has no 8-byte cell", "[encode_dispatch][movx]") {
    // An extend from 8 bytes is not an extend: a qword load is plain MOV_RM.
    // The encoder throws rather than re-reading size 8 as some other cell, as
    // it does for MOVX_RR.
    EncoderInstruction i = make_movx_rm(8, false, physGpr(x64::RAX),
                                        physGpr(x64::RCX), 0);
    MachBuffer mb;
    REQUIRE_THROWS(emit_instr(i, mb));
}

// ===========================================================================
// Memory-destination immediate (MOV_MI / CMP_MI)
// ===========================================================================
//
// `mov qword [rbp-32], 0` / `cmp qword [rbp-216], 4` -- a store or a
// compare whose only source is an immediate, with no register source at
// all. Pinned as BYTES rather than read off a disassembly because these
// rows are selected by a CONJUNCTION predicate over two independent axes
// (immediate width x displacement shape), and picking the wrong row
// still produces a decodable instruction -- just one that consumes a
// different number of immediate or displacement bytes than the size
// predictor budgeted. Every case therefore also asserts the
// predict/emit lockstep.

TEST_CASE("emit_instr: MOV_MI stores an immediate straight to memory",
          "[encode_dispatch][mem_imm]") {
    struct Case {
        const char*                    what;
        uint8_t                        size;
        int                            base;
        int                            index;   // -1 when absent
        uint8_t                        scale;
        int32_t                        disp;
        int64_t                        imm;
        std::initializer_list<uint8_t> bytes;
    };
    const Case cases[] = {
        // C7 /0 : mod=00 reg=000 rm=001 -> ModR/M 0x01.
        { "qword [rcx], 0",        8, x64::RCX, -1, 0, 0, 0,
          { 0x48, 0xC7, 0x01, 0x00, 0x00, 0x00, 0x00 } },
        // disp8 row : mod=01 -> ModR/M 0x41, one displacement byte.
        { "qword [rcx+0x10], 0",   8, x64::RCX, -1, 0, 0x10, 0,
          { 0x48, 0xC7, 0x41, 0x10, 0x00, 0x00, 0x00, 0x00 } },
        // Spill slots, both displacement shapes. A shallow frame offset
        // still fits a signed byte (mod=01 rm=101 -> 0x45) ; only once
        // the frame is deep enough does it widen to disp32 (mod=10 ->
        // 0x85). Getting these two rows the wrong way round is the
        // failure this whole cell's predicate ordering exists to
        // prevent, so both are pinned.
        { "qword [rbp-32], 0",     8, x64::RBP, -1, 0, -32, 0,
          { 0x48, 0xC7, 0x45, 0xE0, 0x00, 0x00, 0x00, 0x00 } },
        { "qword [rbp-216], 0",    8, x64::RBP, -1, 0, -216, 0,
          { 0x48, 0xC7, 0x85, 0x28, 0xFF, 0xFF, 0xFF,
            0x00, 0x00, 0x00, 0x00 } },
        // 32-bit : no REX at all, still a 4-byte immediate.
        { "dword [rcx], 5",        4, x64::RCX, -1, 0, 0, 5,
          { 0xC7, 0x01, 0x05, 0x00, 0x00, 0x00 } },
        // 16-bit : mandatory 0x66 ahead of the opcode, imm16.
        { "word [rcx], 0x100",     2, x64::RCX, -1, 0, 0, 0x100,
          { 0x66, 0xC7, 0x01, 0x00, 0x01 } },
        // 8-bit : a DIFFERENT opcode (C6, not C7) and an imm8.
        { "byte [rcx], 0x42",      1, x64::RCX, -1, 0, 0, 0x42,
          { 0xC6, 0x01, 0x42 } },
        // r13 (low3 = 101) has NO mod=00 form -- the DISP_ZERO_BASE_OK
        // row must be rejected and the disp8 row taken with disp = 0.
        { "qword [r13], 0",        8, x64::R13, -1, 0, 0, 0,
          { 0x49, 0xC7, 0x45, 0x00, 0x00, 0x00, 0x00, 0x00 } },
        // rsp (low3 = 100) forces a SIB byte with no index (0x24).
        { "qword [rsp], 0",        8, x64::RSP, -1, 0, 0, 0,
          { 0x48, 0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x00 } },
        // Scaled index : SIB = scale(8->3)<<6 | rdx<<3 | rcx = 0xD1.
        { "qword [rcx+rdx*8], 0",  8, x64::RCX, x64::RDX, 8, 0, 0,
          { 0x48, 0xC7, 0x04, 0xD1, 0x00, 0x00, 0x00, 0x00 } },
    };
    for (const auto& c : cases) {
        INFO("mov " << c.what);
        EncoderInstruction i = make_instr(Op::MOV_MI);
        i.rd    = physGpr(c.base);
        if (c.index >= 0) i.rs2 = physGpr(c.index);
        i.scale = c.scale;
        i.disp  = c.disp;
        i.imm   = c.imm;
        i.size  = c.size;
        requireEmits(i, expect(c.bytes));
    }
}

TEST_CASE("emit_instr: CMP_MI picks the imm8 short form independently of "
          "the displacement shape", "[encode_dispatch][mem_imm]") {
    struct Case {
        const char*                    what;
        uint8_t                        size;
        int                            base;
        int32_t                        disp;
        int64_t                        imm;
        std::initializer_list<uint8_t> bytes;
    };
    const Case cases[] = {
        // 83 /7 : the sign-extended imm8 short form. mod=00 reg=111
        // rm=001 -> ModR/M 0x39.
        { "qword [rcx], 4",          8, x64::RCX, 0,    4,
          { 0x48, 0x83, 0x39, 0x04 } },
        // Same short immediate but a disp32 -- the cross-product row
        // (IMM_FITS_I8 with no disp constraint) that a scalar predicate
        // could not express. mod=10 rm=101 -> 0xBD ; disp32 = -216.
        { "qword [rbp-216], 4",      8, x64::RBP, -216, 4,
          { 0x48, 0x83, 0xBD, 0x28, 0xFF, 0xFF, 0xFF, 0x04 } },
        // Immediate too wide for the short form : 81 /7 + imm32, at the
        // same mod=00 displacement shape as the first case.
        { "qword [rcx], 0x100",      8, x64::RCX, 0,    0x100,
          { 0x48, 0x81, 0x39, 0x00, 0x01, 0x00, 0x00 } },
        // ... and the wide immediate with a disp8.
        { "qword [rcx+0x10], 0x100", 8, x64::RCX, 0x10, 0x100,
          { 0x48, 0x81, 0x79, 0x10, 0x00, 0x01, 0x00, 0x00 } },
        // 32-bit short form : no REX.
        { "dword [rcx], 4",          4, x64::RCX, 0,    4,
          { 0x83, 0x39, 0x04 } },
        // 8-bit has no short form -- its immediate is already one byte,
        // and the opcode is 0x80, not 0x83.
        { "byte [rcx], 4",           1, x64::RCX, 0,    4,
          { 0x80, 0x39, 0x04 } },
    };
    for (const auto& c : cases) {
        INFO("cmp " << c.what);
        EncoderInstruction i = make_instr(Op::CMP_MI);
        i.rd   = physGpr(c.base);
        i.disp = c.disp;
        i.imm  = c.imm;
        i.size = c.size;
        requireEmits(i, expect(c.bytes));
    }
}

TEST_CASE("emit_instr: CMP_MR is the store-ORDER compare, distinct from CMP_RM",
          "[encode_dispatch][mem_imm]") {
    // `cmp [rcx], rdx` is opcode 39 /r ; `cmp rdx, [rcx]` is 3B /r. Same two
    // operands, opposite subtraction -- so the two rows are NOT
    // interchangeable and the byte that distinguishes them is pinned here.
    {
        EncoderInstruction i = make_instr(Op::CMP_MR);
        i.rd  = physGpr(x64::RCX);   // memory base
        i.rs1 = physGpr(x64::RDX);   // register compared against it
        requireEmits(i, expect({ 0x48, 0x39, 0x11 }));
    }
    {
        // Same two registers through the load-fused row: a different opcode
        // AND different slot wiring. CMP_RM is MemBasePos::Rs2, so the
        // canonicalization shifts rs2 (base) into rs1 and the surviving
        // register operand is read from rd -- not from rs1 as on CMP_MR.
        // The two rows are not interchangeable in either respect.
        EncoderInstruction i = make_instr(Op::CMP_RM);
        i.rd  = physGpr(x64::RDX);   // the register operand
        i.rs2 = physGpr(x64::RCX);   // memory base
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(bytes_of(mb) == expect({ 0x48, 0x3B, 0x11 }));
    }
}

// ===========================================================================
// Atomics + segment override + absolute addressing
// ===========================================================================
//
// These are the encoder prerequisites for atomics and threadlocal. Every
// expectation below is the Intel SDM encoding, cross-checked against the FASM
// oracle that generated the table rows. They are pinned as BYTES because these
// add new PREFIX bytes, and rendered asm is not ground truth for prefixes --
// a wrong prefix order still decodes, just to something else.

TEST_CASE("emit_instr: LOCK prefix precedes REX on a memory-dest RMW",
          "[encode_dispatch][atomics]") {
    // lock add [rcx], rdx  ->  F0 48 01 11
    // Order is load-bearing: [LOCK][segment][mandatory][REX][opcode]. REX must
    // sit directly ahead of the opcode, so a legacy prefix emitted after it
    // would be decoded as a separate prefix and the REX ignored.
    EncoderInstruction i = make_instr(Op::ADD_MR);
    i.rd  = physGpr(x64::RCX);   // memory base
    i.rs1 = physGpr(x64::RDX);   // source register
    i.setFlag(FLAG_LOCK);
    requireEmits(i, expect({ 0xF0, 0x48, 0x01, 0x11 }));
}

TEST_CASE("emit_instr: atomic RMW opcodes", "[encode_dispatch][atomics]") {
    struct Case { Op op; std::initializer_list<uint8_t> bytes; };
    // xchg carries no F0: the ISA locks it implicitly when the destination is
    // memory, so emitting one would be redundant (and is not what a reference
    // assembler produces).
    const Case cases[] = {
        { Op::XADD_MR,    { 0xF0, 0x48, 0x0F, 0xC1, 0x11 } },
        { Op::CMPXCHG_MR, { 0xF0, 0x48, 0x0F, 0xB1, 0x11 } },
    };
    for (const auto& c : cases) {
        EncoderInstruction i = make_instr(c.op);
        i.rd  = physGpr(x64::RCX);
        i.rs1 = physGpr(x64::RDX);
        i.setFlag(FLAG_LOCK);
        requireEmits(i, expect(c.bytes));
    }
    {
        EncoderInstruction i = make_instr(Op::XCHG_MR);
        i.rd  = physGpr(x64::RCX);
        i.rs1 = physGpr(x64::RDX);
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(bytes_of(mb) == expect({ 0x48, 0x87, 0x11 }));
    }
}

TEST_CASE("emit_instr: fences and PAUSE are fixed no-operand forms",
          "[encode_dispatch][atomics]") {
    struct Case { Op op; std::initializer_list<uint8_t> bytes; };
    const Case cases[] = {
        { Op::MFENCE, { 0x0F, 0xAE, 0xF0 } },
        { Op::LFENCE, { 0x0F, 0xAE, 0xE8 } },
        { Op::SFENCE, { 0x0F, 0xAE, 0xF8 } },
        { Op::PAUSE,  { 0xF3, 0x90 } },
    };
    for (const auto& c : cases) {
        EncoderInstruction i = make_instr(c.op);
        requireEmits(i, expect(c.bytes));
    }
}

TEST_CASE("emit_instr: a prefetch's address sits where a load's does", "[encode_dispatch][prefetch]") {
    struct Case { Op op; int base; int index; uint8_t scale; int32_t disp; std::vector<uint8_t> bytes; };
    const Case cases[] = {
        { Op::PREFETCHNTA_M, x64::RCX, -1, 1, 0,       expect({ 0x0F, 0x18, 0x01 }) },
        { Op::PREFETCHT2_M,  x64::R9,  -1, 1, 0,       expect({ 0x41, 0x0F, 0x18, 0x19 }) },
        { Op::PREFETCHT1_M,  x64::RDX, -1, 1, 0x10000, expect({ 0x0F, 0x18, 0x92, 0x00, 0x00, 0x01, 0x00 }) },
        { Op::PREFETCHT0_M,  x64::R8, x64::R13, 8, -64, expect({ 0x43, 0x0F, 0x18, 0x4C, 0xE8, 0xC0 }) },
    };
    for (const Case& c : cases) {
        INFO(opToString(c.op));
        EncoderInstruction i = make_instr(c.op);
        i.rs1 = physGpr(c.base);
        if (c.index >= 0) i.rs2 = physGpr(c.index);
        i.scale = c.scale;
        i.disp = c.disp;
        requireEmits(i, c.bytes);
    }
}

TEST_CASE("emit_instr: VEX rows honour segment override + absolute disp32",
          "[encode_dispatch][threadlocal][segment]") {
    // The VEX path is a SEPARATE emitter that returns before the legacy
    // prefix/displacement steps, so it must match them on both counts:
    //
    //   1. It emits the segment prefix. Without it a `gs:` VEX operand
    //      silently addresses DS -- while instr_emit_size counts the byte,
    //      so emit and predict disagree by one.
    //   2. It honours the absolute form's MANDATORY disp32 rather than
    //      emitting `row.disp_size` displacement bytes. With a disp_size==0 row
    //      that would be a truncated instruction: the CPU consumes the next
    //      instruction's first four bytes as the displacement.
    //
    // DISP_ZERO_BASE_OK selects a disp_size==0 row for a base-less operand
    // with disp==0, which is exactly the shape the third block below pins.
    {
        // vmovdqu ymm0, gs:[0x1480]  -- no base, non-zero disp.
        EncoderInstruction i = make_instr(Op::VMOVDQU_RM);
        i.rd = physVec(x64::XMM0);
        i.rs1 = NO_REG;
        i.disp = 0x1480;
        i.segOverride = 0x65;
        i.size = 32;
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(mb.size() >= 1);
        REQUIRE(bytes_of(mb)[0] == 0x65);          // segment prefix, before VEX
        REQUIRE(instr_emit_size(i) == mb.size());  // emit/predict lockstep
        // Mandatory disp32 present even though nothing else forced a width.
        REQUIRE(bytes_of(mb).size() >= 4);
        const auto b = bytes_of(mb);
        REQUIRE(b[b.size() - 4] == 0x80);
        REQUIRE(b[b.size() - 3] == 0x14);
        REQUIRE(b[b.size() - 2] == 0x00);
        REQUIRE(b[b.size() - 1] == 0x00);
    }
    {
        // Same, WITH an index: vmovdqu ymm0, gs:[0x1480 + rcx*8].
        EncoderInstruction i = make_instr(Op::VMOVDQU_RM);
        i.rd = physVec(x64::XMM0);
        i.rs1 = NO_REG;
        i.rs2 = physGpr(x64::RCX);
        i.scale = 8;
        i.disp = 0x1480;
        i.segOverride = 0x65;
        i.size = 32;
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(bytes_of(mb)[0] == 0x65);
        REQUIRE(instr_emit_size(i) == mb.size());
    }
    {
        // disp == 0 : the row selected has disp_size 0, so ONLY the absolute
        // override supplies the four mandatory bytes. Without it this emits a
        // truncated instruction and mispredicts its size by 4.
        EncoderInstruction i = make_instr(Op::VMOVDQU_RM);
        i.rd = physVec(x64::XMM0);
        i.rs1 = NO_REG;
        i.rs2 = physGpr(x64::RCX);
        i.scale = 8;
        i.disp = 0;
        i.segOverride = 0x65;
        i.size = 32;
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(instr_emit_size(i) == mb.size());
        const auto b = bytes_of(mb);
        REQUIRE(b[b.size() - 4] == 0x00);
        REQUIRE(b[b.size() - 3] == 0x00);
        REQUIRE(b[b.size() - 2] == 0x00);
        REQUIRE(b[b.size() - 1] == 0x00);
    }
}

TEST_CASE("emit_instr: segment override + absolute (no-base) addressing",
          "[encode_dispatch][threadlocal]") {
    // The TCB-read shape. A missing base is NOT register 0: the ISA encodes it
    // as ModRM.mod=00 + rm=100 (SIB) + SIB.base=101 + a MANDATORY disp32.
    // Read as register 0, a base-less operand silently becomes [rax + disp].
    {
        // mov rax, gs:[0x1480]  ->  65 48 8B 04 25 80 14 00 00
        EncoderInstruction i = make_instr(Op::MOV_RM);
        i.rd = physGpr(x64::RAX);
        i.rs1 = NO_REG;              // no base
        i.disp = 0x1480;
        i.segOverride = 0x65;        // GS
        requireEmits(i, expect({ 0x65, 0x48, 0x8B, 0x04, 0x25, 0x80, 0x14, 0x00, 0x00 }));
    }
    {
        // mov rax, fs:[0x28] -- disp FITS in a byte, but the absolute form
        // still requires disp32, so the row's disp8 width must be overridden.
        EncoderInstruction i = make_instr(Op::MOV_RM);
        i.rd = physGpr(x64::RAX);
        i.rs1 = NO_REG;
        i.disp = 0x28;
        i.segOverride = 0x64;        // FS
        requireEmits(i, expect({ 0x64, 0x48, 0x8B, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00 }));
    }
    {
        // mov rax, gs:[rcx*8 + 0x1480] -- absolute WITH an index.
        EncoderInstruction i = make_instr(Op::MOV_RM);
        i.rd = physGpr(x64::RAX);
        i.rs1 = NO_REG;
        i.rs2 = physGpr(x64::RCX);
        i.scale = 8;
        i.disp = 0x1480;
        i.segOverride = 0x65;
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(bytes_of(mb) ==
                expect({ 0x65, 0x48, 0x8B, 0x04, 0xCD, 0x80, 0x14, 0x00, 0x00 }));
    }
    {
        // No override, base present : the ordinary form is untouched.
        EncoderInstruction i = make_instr(Op::MOV_RM);
        i.rd = physGpr(x64::RAX);
        i.rs1 = physGpr(x64::RCX);
        i.disp = 0x10;
        MachBuffer mb;
        REQUIRE(emit_instr(i, mb));
        REQUIRE(bytes_of(mb) == expect({ 0x48, 0x8B, 0x41, 0x10 }));
    }
}

TEST_CASE("emit_instr: size=1 Force REX skips mem base (rsp/r12 SIB)",
          "[encode_dispatch][encoder_matrix]") {
    // build_rex must not treat rsp-as-base like spl (a redundant 0x40 on
    // `mov al, [rsp+16]`): address components do not participate in the
    // SPL/AH Force rule; data-reg spl still needs it.
    {
        EncoderInstruction i = make_instr(Op::MOV_RM);
        i.rd = physGpr(x64::RAX);
        i.rs1 = physGpr(x64::RSP);
        i.size = 1;
        i.disp = 0x10;
        // 8A 44 24 10 -- no empty REX.40
        requireEmits(i, expect({ 0x8A, 0x44, 0x24, 0x10 }));
    }
    {
        EncoderInstruction i = make_instr(Op::MOV_RM);
        i.rd = physGpr(x64::RSP);  // spl
        i.rs1 = physGpr(x64::RCX);
        i.size = 1;
        i.disp = 0x10;
        // 40 8A 61 10 -- mandatory REX for spl destination
        requireEmits(i, expect({ 0x40, 0x8A, 0x61, 0x10 }));
    }
}

TEST_CASE("instr_emit_size: a compiler flag on a load does not change its size",
          "[encode_dispatch][flags]") {
    // FLAG_PROMO_PRELOAD shares bit 17 with FLAG_CALL_DIRECT_REL32; a size predictor
    // reading that bit on ANY op as "a 5-byte direct call" would predict every LICM
    // promotion preload at 5 bytes whatever it encodes to. The predictor must agree
    // with the emitted bytes with every compiler-only flag set.
    EncoderInstruction ld = toEncoder(Instr::mov_rm(physGpr(x64::RAX),
                                                    physGpr(x64::RBP), -0x120));
    MachBuffer plain;
    REQUIRE(emit_instr(ld, plain));
    ld.setFlag(FLAG_PROMO_PRELOAD);
    MachBuffer flagged;
    REQUIRE(emit_instr(ld, flagged));
    CHECK(flagged.size() == plain.size());
    CHECK(instr_emit_size(ld) == flagged.size());
}

TEST_CASE("encode: an extend from a size with no row is refused, not re-read as 4 bytes",
          "[encode_dispatch][movx]") {
    // MOVX_RR's size is its SOURCE width and the table has 1/2/4-byte rows. A size-8
    // extend falling through to the 4-byte row would encode movsxd while the interpreter
    // reads it as the identity: the two engines would disagree on one instruction.
    const VReg rcx = physGpr(x64::RCX);
    for (uint8_t sz : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        MachBuffer mb;
        REQUIRE(emit_synth(Op::MOVX_RR, rcx, rcx, NO_REG, 0, 0, sz, mb));
        CHECK(mb.size() > 0);
    }
    MachBuffer mb;
    REQUIRE_THROWS_WITH(emit_synth(Op::MOVX_RR, rcx, rcx, NO_REG, 0, 0, 8, mb),
                        Catch::Contains("1/2/4-byte sources only"));
}

TEST_CASE("encode: a 64-bit op's imm32 out of range is refused, not truncated",
          "[encode_dispatch][imm]") {
    // The CPU sign-extends a 64-bit op's imm32, so 2^32 is not representable. Written as
    // its low 32 bits, `add r13, 4294967296` would encode as `add r13, 0` (an LSR induction
    // step: every hash key in one bucket, JIT only).
    const VReg rcx = physGpr(x64::RCX);
    MachBuffer fits;
    REQUIRE(emit_synth(Op::ADD_RI, rcx, rcx, NO_REG, INT32_MAX, 0, 8, fits));
    MachBuffer neg;
    REQUIRE(emit_synth(Op::ADD_RI, rcx, rcx, NO_REG, INT32_MIN, 0, 8, neg));
    MachBuffer wide;
    REQUIRE_THROWS_WITH(emit_synth(Op::ADD_RI, rcx, rcx, NO_REG, int64_t(1) << 32, 0, 8, wide),
                        Catch::Contains("does not fit the sign-extended imm32"));
    // A 32-bit op takes the low 32 bits by definition: 0xFFFFFFFF is `add ecx, -1`.
    MachBuffer narrow;
    REQUIRE(emit_synth(Op::ADD_RI, rcx, rcx, NO_REG, 0xFFFFFFFFLL, 0, 4, narrow));
}

TEST_CASE("encode: a BMI GPR op's VEX.W follows its operand size", "[encode_dispatch][vex]") {
    // The rows are probed at 64 bits (W=1). Encoded as `blsr rsi, rsi`, `blsr esi, esi`
    // in #asm would set ZF and the result's upper half from the whole register.
    // 3-byte VEX: C4, RXB.mmmmm, W.vvvv.L.pp -- W is bit 7 of the third byte.
    const VReg rsi = physGpr(x64::RSI);
    for (Op op : {Op::BLSR_RR, Op::ANDN_RR}) {
        MachBuffer narrow;
        REQUIRE(emit_synth(op, rsi, rsi, rsi, 0, 0, 4, narrow));
        MachBuffer wide;
        REQUIRE(emit_synth(op, rsi, rsi, rsi, 0, 0, 8, wide));
        REQUIRE(narrow.size() == wide.size());
        CHECK(narrow.data()[0] == 0xC4);
        CHECK((narrow.data()[2] & 0x80) == 0);
        CHECK((wide.data()[2] & 0x80) != 0);
    }
}

// EVEX: the table's EVEX rows against FASM's bytes for the same
// instruction (prephorm --assemble), the predictor against the emitted length, and the
// listing. An instruction needs EVEX at 64 bytes or with a register above 15.
TEST_CASE("encode: EVEX 3-operand forms match FASM", "[encode_dispatch][evex]") {
    struct Case {
        Op op;
        int rd, rs1, rs2;
        uint8_t size;
        std::vector<uint8_t> fasm;
        const char* listing;
    };
    const Case cases[] = {
        {Op::VADDPD_RR, 1, 3, 0, 64, expect({0x62, 0xF1, 0xE5, 0x48, 0x58, 0xC8}), "vaddpd zmm1, zmm3, zmm0"},
        {Op::VADDPD_RR, 17, 25, 8, 64, expect({0x62, 0xC1, 0xB5, 0x40, 0x58, 0xC8}), "vaddpd zmm17, zmm25, zmm8"},
        {Op::VADDPD_RR, 17, 3, 0, 16, expect({0x62, 0xE1, 0xE5, 0x08, 0x58, 0xC8}), "vaddpd xmm17, xmm3, xmm0"},
        {Op::VADDPD_RR, 1, 3, 31, 32, expect({0x62, 0x91, 0xE5, 0x28, 0x58, 0xCF}), "vaddpd ymm1, ymm3, ymm31"},
        {Op::VPAND_RR, 2, 4, 6, 64, expect({0x62, 0xF1, 0xDD, 0x48, 0xDB, 0xD6}), "vpandq zmm2, zmm4, zmm6"},
        {Op::VFMADD231PD_RR, 9, 31, 23, 64, expect({0x62, 0x32, 0x85, 0x40, 0xB8, 0xCF}),
         "vfmadd231pd zmm9, zmm31, zmm23"},
        // The other register shapes: 2-operand, immediate, broadcast, widening, narrowing.
        {Op::VMOVDQU_RR, 17, 2, -1, 64, expect({0x62, 0xE1, 0xFE, 0x48, 0x6F, 0xCA}), "vmovdqu64 zmm17, zmm2"},
        {Op::VPSHUFD_RI, 1, 17, -1, 64, expect({0x62, 0xB1, 0x7D, 0x48, 0x70, 0xC9, 0x05}), "vpshufd zmm1, zmm17, 5"},
        {Op::VSHUFPS_RRRI, 1, 3, 30, 64, expect({0x62, 0x91, 0x64, 0x48, 0xC6, 0xCE, 0x05}),
         "vshufps zmm1, zmm3, zmm30, 5"},
        {Op::VBROADCASTSD_RR, 17, 2, -1, 64, expect({0x62, 0xE2, 0xFD, 0x48, 0x19, 0xCA}), "vbroadcastsd zmm17, xmm2"},
        {Op::VCVTPS2PD_RR, 1, 17, -1, 64, expect({0x62, 0xB1, 0x7C, 0x48, 0x5A, 0xC9}), "vcvtps2pd zmm1, ymm17"},
        {Op::VCVTPD2PS_RR, 17, 1, -1, 64, expect({0x62, 0xE1, 0xFD, 0x48, 0x5A, 0xC9}), "vcvtpd2ps ymm17, zmm1"},
    };
    for (const Case& c : cases) {
        INFO(c.listing);
        const bool hasImm = desc(c.op).fasm_kind == InstrDesc::FasmKind::AVX_2OP_RRI ||
                            desc(c.op).fasm_kind == InstrDesc::FasmKind::AVX_3OP_RRI;
        const VReg rs2 = c.rs2 >= 0 ? physVec(c.rs2) : NO_REG;
        MachBuffer mb;
        REQUIRE(emit_synth(c.op, physVec(c.rd), physVec(c.rs1), rs2, hasImm ? 5 : 0, 0, c.size, mb));
        CHECK(bytes_of(mb) == c.fasm);
        EncoderInstruction in = make_instr(c.op);
        in.rd = physVec(c.rd);
        in.rs1 = physVec(c.rs1);
        in.rs2 = rs2;
        in.imm = hasImm ? 5 : 0;
        in.size = c.size;
        CHECK(needsEvex(in));
        CHECK(instr_emit_size(in) == c.fasm.size());
        CHECK(inphorm::formatInstr(in, inphorm::InstrView::Machine) == c.listing);
    }
}

// disp8*N across tuple types and lengths, through the whole dispatcher (cell, variant,
// bytes, predicted size), against FASM. prephorm checks the same boundaries at zmm for every
// EVEX memory op; these add the xmm / ymm lengths, where N differs.
TEST_CASE("encode: EVEX memory forms compress the displacement by N", "[encode_dispatch][evex]") {
    struct Case {
        Op op;
        int data, src, base;      // physical indices; src only for the 3-operand form
        uint8_t size;
        int32_t disp;
        std::vector<uint8_t> fasm;
        const char* what;
    };
    const Case cases[] = {
        {Op::VMOVUPD_RM, 17, -1, x64::RCX, 16, 2032, expect({0x62, 0xE1, 0xFD, 0x08, 0x10, 0x49, 0x7F}),
         "full vector, xmm: N 16, 127 units"},
        {Op::VMOVUPD_RM, 17, -1, x64::RCX, 16, 2048,
         expect({0x62, 0xE1, 0xFD, 0x08, 0x10, 0x89, 0x00, 0x08, 0x00, 0x00}), "full vector, xmm: 128 units, disp32"},
        {Op::VMOVUPD_RM, 17, -1, x64::RCX, 32, -4096, expect({0x62, 0xE1, 0xFD, 0x28, 0x10, 0x49, 0x80}),
         "full vector, ymm: N 32, -128 units"},
        {Op::VMOVUPD_RM, 17, -1, x64::RCX, 32, -4128,
         expect({0x62, 0xE1, 0xFD, 0x28, 0x10, 0x89, 0xE0, 0xEF, 0xFF, 0xFF}), "full vector, ymm: -129 units, disp32"},
        {Op::VBROADCASTSD_RM, 17, -1, x64::RCX, 32, 1016, expect({0x62, 0xE2, 0xFD, 0x28, 0x19, 0x49, 0x7F}),
         "scalar broadcast, ymm: N 8, constant"},
        {Op::VBROADCASTSD_RM, 1, -1, x64::RCX, 64, 1024,
         expect({0x62, 0xF2, 0xFD, 0x48, 0x19, 0x89, 0x00, 0x04, 0x00, 0x00}), "scalar broadcast, zmm: N 8, 128 units"},
        {Op::VPMOVZXBD_RM, 17, -1, x64::RCX, 32, 24, expect({0x62, 0xE2, 0x7D, 0x28, 0x31, 0x49, 0x03}),
         "quarter vector, ymm: N 8"},
        {Op::VPMOVZXBD_RM, 17, -1, x64::RCX, 32, 25,
         expect({0x62, 0xE2, 0x7D, 0x28, 0x31, 0x89, 0x19, 0x00, 0x00, 0x00}), "quarter vector, ymm: not a multiple"},
        {Op::VADDPD_RM_MEM, 1, 3, x64::R9, 64, 8128, expect({0x62, 0xD1, 0xE5, 0x48, 0x58, 0x49, 0x7F}),
         "3-operand, zmm, base r9"},
        {Op::VMOVUPD_MR, 30, -1, x64::RDX, 64, 64, expect({0x62, 0x61, 0xFD, 0x48, 0x11, 0x72, 0x01}),
         "store from zmm30"},
    };
    for (const Case& c : cases) {
        INFO(c.what);
        EncoderInstruction in = make_instr(c.op);
        const VReg data = physVec(c.data);
        const VReg base = physGpr(c.base);
        switch (desc(c.op).mem_base_pos) {
        case MemBasePos::Rs1: in.rd = data; in.rs1 = base; break;
        case MemBasePos::Rd:  in.rd = base; in.rs1 = data; break;
        case MemBasePos::Rs2: in.rd = data; in.rs1 = physVec(c.src); in.rs2 = base; break;
        default: FAIL("unexpected MemBasePos");
        }
        in.size = c.size;
        in.disp = c.disp;
        MachBuffer mb;
        REQUIRE(emit_instr(in, mb));
        CHECK(bytes_of(mb) == c.fasm);
        CHECK(instr_emit_size(in) == c.fasm.size());
    }
}

TEST_CASE("encode: VEX stays VEX; an op without an EVEX form refuses EVEX", "[encode_dispatch][evex]") {
    // Low registers at 32 bytes: the VEX row, two-byte prefix, as before EVEX existed.
    MachBuffer vex;
    REQUIRE(emit_synth(Op::VADDPD_RR, physVec(1), physVec(3), physVec(0), 0, 0, 32, vex));
    CHECK(bytes_of(vex) == expect({0xC5, 0xE5, 0x58, 0xC8}));
    // The VEX compares write a mask register in their EVEX form (a different op, D7), so
    // they have no EVEX row: a zmm width or a high register is refused, not truncated.
    MachBuffer mb;
    CHECK_THROWS_AS(emit_synth(Op::VPCMPEQB_RR, physVec(1), physVec(3), physVec(0), 0, 0, 64, mb),
                    std::runtime_error);
    CHECK_THROWS_AS(emit_synth(Op::VPCMPEQB_RR, physVec(16), physVec(3), physVec(0), 0, 0, 32, mb),
                    std::runtime_error);
    // A VEX row handed a register above 15 directly refuses rather than masking bit 4 away.
    const EncRow* row = nullptr;
    {
        EncoderInstruction low = make_instr(Op::VPCMPEQB_RR);
        low.rd = physVec(1);
        low.rs1 = physVec(3);
        low.rs2 = physVec(0);
        low.size = 32;
        row = row_for(low);
    }
    REQUIRE(row);
    EncoderInstruction high = make_instr(Op::VPCMPEQB_RR);
    high.rd = physVec(17);
    high.rs1 = physVec(3);
    high.rs2 = physVec(0);
    high.size = 32;
    CHECK_THROWS_AS(encode_row(*row, high, mb, MemBasePos::None), std::runtime_error);
}

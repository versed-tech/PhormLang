// MachBuffer unit tests.
//
// Tests the byte buffer in isolation against hand-written expected
// byte sequences. Covers: direct emission, forward+backward label
// fixups (rel8/rel32), alignment with multi-byte NOP encodings,
// relocation records.
//
// See `inphorm/mach_buffer.h`.

#include <inphorm/mach_buffer.h>

#include <conphorm/catch.hpp>

#include <cstdint>
#include <vector>

namespace {

// Convenience: return the buffer's bytes as a vector for easy
// REQUIRE comparison against hand-written expected sequences.
std::vector<uint8_t> bytes_of(const MachBuffer& mb) {
    return std::vector<uint8_t>(mb.data(), mb.data() + mb.size());
}

// Build an expected-bytes vector from an initializer list.
std::vector<uint8_t> expect(std::initializer_list<uint8_t> bs) {
    return std::vector<uint8_t>(bs);
}

} // namespace

// ===========================================================================
// Direct emission
// ===========================================================================

TEST_CASE("mach_buffer: emit_u8 appends one byte", "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_u8(0xAB);
    REQUIRE(mb.cursor() == 1);
    REQUIRE(bytes_of(mb) == expect({ 0xAB }));
}

TEST_CASE("mach_buffer: emit_u32 is little-endian", "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_u32(0xDEADBEEFu);
    REQUIRE(bytes_of(mb) == expect({ 0xEF, 0xBE, 0xAD, 0xDE }));
}

TEST_CASE("mach_buffer: emit_u64 is little-endian", "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_u64(0x0123456789ABCDEFu);
    REQUIRE(bytes_of(mb) == expect({ 0xEF, 0xCD, 0xAB, 0x89,
                                     0x67, 0x45, 0x23, 0x01 }));
}

TEST_CASE("mach_buffer: emit_int dispatches on byte_count", "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_int(int64_t{-1}, 1);              // 0xFF
    mb.emit_int(int64_t{-1}, 4);              // 0xFF 0xFF 0xFF 0xFF
    REQUIRE(bytes_of(mb) == expect({ 0xFF, 0xFF, 0xFF, 0xFF, 0xFF }));
}

TEST_CASE("mach_buffer: emit(bytes, n) copies n bytes", "[mach_buffer]") {
    MachBuffer mb;
    const uint8_t blob[] = { 0x48, 0x89, 0xC3 };  // mov rbx, rax
    mb.emit(blob, 3);
    REQUIRE(bytes_of(mb) == expect({ 0x48, 0x89, 0xC3 }));
}

// ===========================================================================
// Labels — forward (use before bind)
// ===========================================================================

TEST_CASE("mach_buffer: forward Rel32 — emits 4 placeholder bytes patched at finalize",
          "[mach_buffer]") {
    MachBuffer mb;
    LabelId L = mb.label();

    // Pretend this is `jmp Rel32`: opcode 0xE9 + 4 displacement bytes.
    mb.emit_u8(0xE9);
    mb.use(L, RelKind::Rel32);

    // Cursor is now at offset 5; pad some random body bytes.
    mb.emit_u8(0xAA);
    mb.emit_u8(0xBB);
    mb.emit_u8(0xCC);
    mb.emit_u8(0xDD);
    mb.emit_u8(0xEE);   // 5 bytes of body

    mb.bind(L);          // L is at offset 10
    mb.finalize();

    // Displacement = bound_offset - (patch_offset + 4) = 10 - (1 + 4) = 5.
    REQUIRE(bytes_of(mb) == expect({
        0xE9,                         // opcode
        0x05, 0x00, 0x00, 0x00,       // disp32 = +5
        0xAA, 0xBB, 0xCC, 0xDD, 0xEE  // body
    }));
}

TEST_CASE("mach_buffer: backward Rel8 — negative displacement", "[mach_buffer]") {
    MachBuffer mb;
    LabelId L = mb.label();

    mb.bind(L);                       // L is at offset 0
    mb.emit_u8(0x90);                 // pad: 1 nop
    mb.emit_u8(0x90);                 // pad: 1 nop

    // `jmp short` — opcode 0xEB + 1 byte signed displacement.
    mb.emit_u8(0xEB);
    mb.use(L, RelKind::Rel8);

    mb.finalize();

    // Disp = 0 - (3 + 1) = -4 -> 0xFC.
    REQUIRE(bytes_of(mb) == expect({ 0x90, 0x90, 0xEB, 0xFC }));
}

TEST_CASE("mach_buffer: Rel8Preferred treated as Rel32 (no relaxation)", "[mach_buffer]") {
    // The forward-relax slot. The buffer must reserve 4 bytes (no relaxation),
    // so a future single-pass upgrade can shrink without breaking
    // callers that already pass Rel8Preferred.
    MachBuffer mb;
    LabelId L = mb.label();

    mb.emit_u8(0xE9);
    mb.use(L, RelKind::Rel8Preferred);
    REQUIRE(mb.cursor() == 5);        // 1 opcode + 4 placeholder

    mb.bind(L);
    mb.finalize();
    REQUIRE(bytes_of(mb) == expect({ 0xE9, 0x00, 0x00, 0x00, 0x00 }));
}

TEST_CASE("mach_buffer: multiple uses of same label fix up independently",
          "[mach_buffer]") {
    MachBuffer mb;
    LabelId L = mb.label();

    mb.emit_u8(0xE9);
    mb.use(L, RelKind::Rel32);        // patch_offset = 1, disp = T - 5
    mb.emit_u8(0xE9);
    mb.use(L, RelKind::Rel32);        // patch_offset = 6, disp = T - 10
    mb.emit_u8(0xAA);                 // body byte

    mb.bind(L);                       // L at offset 11
    mb.finalize();

    // First disp:  11 - (1+4)  = 6   -> 06 00 00 00
    // Second disp: 11 - (6+4)  = 1   -> 01 00 00 00
    REQUIRE(bytes_of(mb) == expect({
        0xE9, 0x06, 0x00, 0x00, 0x00,
        0xE9, 0x01, 0x00, 0x00, 0x00,
        0xAA
    }));
}

// ===========================================================================
// Alignment — Intel SDM multi-byte NOP table
// ===========================================================================

TEST_CASE("mach_buffer: align(16, ...) is a no-op when already aligned",
          "[mach_buffer]") {
    MachBuffer mb;
    // Cursor is 0, which is 16-aligned.
    mb.align(16, 15);
    REQUIRE(mb.cursor() == 0);
}

TEST_CASE("mach_buffer: align(8, 15) pads from offset 1 with a 7-byte NOP",
          "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_u8(0x11);                 // cursor = 1
    mb.align(8, 15);                  // need 7 bytes of pad
    REQUIRE(mb.cursor() == 8);
    // 7-byte NOP: 0F 1F 80 00 00 00 00
    REQUIRE(bytes_of(mb) == expect({
        0x11,
        0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00
    }));
}

TEST_CASE("mach_buffer: align skips when pad exceeds budget", "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_u8(0x11);                 // cursor = 1
    mb.align(16, 4);                  // would need 15 bytes; budget is 4
    REQUIRE(mb.cursor() == 1);        // alignment skipped
    REQUIRE(bytes_of(mb) == expect({ 0x11 }));
}

TEST_CASE("mach_buffer: align large pad uses multiple 9-byte NOPs",
          "[mach_buffer]") {
    MachBuffer mb;
    mb.emit_u8(0xAA);                 // cursor = 1
    mb.align(32, 31);                 // need 31 bytes pad: three 9-byte + one 4-byte

    REQUIRE(mb.cursor() == 32);
    // Expect: 0xAA + 3 * (66 0F 1F 84 00 00 00 00 00) + (0F 1F 40 00)
    std::vector<uint8_t> expected = { 0xAA };
    const uint8_t nop9[] = { 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 };
    const uint8_t nop4[] = { 0x0F, 0x1F, 0x40, 0x00 };
    for (int i = 0; i < 3; ++i) {
        expected.insert(expected.end(), nop9, nop9 + 9);
    }
    expected.insert(expected.end(), nop4, nop4 + 4);
    REQUIRE(bytes_of(mb) == expected);
}

// ===========================================================================
// Compound: a realistic mini-function (prologue + branch + epilogue)
// ===========================================================================

TEST_CASE("mach_buffer: realistic miniature -- jcc skip pattern", "[mach_buffer]") {
    // Encode:
    //   cmp rcx, 0         ; 48 83 F9 00
    //   je  .Lend          ; 0F 84 <rel32>
    //   mov rax, 1         ; 48 C7 C0 01 00 00 00
    // .Lend:
    //   ret                ; C3
    MachBuffer mb;
    LabelId Lend = mb.label();

    mb.emit(reinterpret_cast<const uint8_t*>("\x48\x83\xF9\x00"), 4);  // cmp rcx, 0
    mb.emit_u8(0x0F); mb.emit_u8(0x84);                                // je rel32
    mb.use(Lend, RelKind::Rel32);
    mb.emit(reinterpret_cast<const uint8_t*>("\x48\xC7\xC0\x01\x00\x00\x00"), 7);  // mov rax, 1
    mb.bind(Lend);
    mb.emit_u8(0xC3);                                                  // ret

    mb.finalize();

    // After `je`'s 4 disp bytes (offset 6..9), we're at offset 10.
    // The 7-byte mov puts Lend at offset 17.
    // Disp = 17 - (6 + 4) = 7  -> 07 00 00 00
    REQUIRE(bytes_of(mb) == expect({
        0x48, 0x83, 0xF9, 0x00,                       // cmp rcx, 0
        0x0F, 0x84, 0x07, 0x00, 0x00, 0x00,           // je +7
        0x48, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00,     // mov rax, 1
        0xC3                                           // ret
    }));
}

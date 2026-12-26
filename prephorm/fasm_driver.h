#pragma once

// ============================================================================
// FASM driver -- prephorm-private FASM library wrapper
// ============================================================================
//
// FASM loaded at run time -- FASMX64.DLL on Windows, libfasm.so on Linux (the same
// engine and entry points, built as a fixed low-address image; see fasm_driver.cpp) --
// plus a one-shot 1 MiB scratch buffer FASM uses to emit assembled bytes. Exposes the
// byte oracle prephorm probes during enc_table.gen.cpp generation.
//
// It lives here so `inphorm.lib` carries zero FASM symbols: prephorm is the sole
// consumer of this header and the only binary in the repo that links FASM.

#include <cstdint>
#include <string>
#include <vector>

// FASM return codes
#define FASM_OK 0
#define FASM_WORKING 1
#define FASM_ERROR 2
#define FASM_INVALID_PARAMETER -1
#define FASM_OUT_OF_MEMORY -2
#define FASM_STACK_OVERFLOW -3
#define FASM_SOURCE_NOT_FOUND -4
#define FASM_UNEXPECTED_END_OF_SOURCE -5
#define FASM_CANNOT_GENERATE_CODE -6
#define FASM_FORMAT_LIMITATIONS_EXCEDDED -7
#define FASM_WRITE_FAILED -8
#define FASM_INVALID_DEFINITION -9

// FASM's 32-bit words (DWORD in its Windows headers): its addresses are 32-bit, which is why
// the scratch buffer lives below 4 GB.
struct FASM_STATE {
    uint32_t condition;
    union {
        uint32_t output_length;
        uint32_t error_code;
    };
    union {
        uint32_t output_data;
        uint32_t error_line;
    };
};

struct LINE_HEADER {
    uint32_t file_path;
    uint32_t line_number;
    union {
        uint32_t file_offset;
        uint32_t macro_calling_line;
    };
    uint32_t macro_line;
};

// The FASMERR_* / FASM_* name of an error or return code, "CODE_UNKNOWN" otherwise.
const char* get_fasm_error_code(int code);
const char* get_fasm_return_code(int code);

namespace prephorm {

bool fasm_init();
void fasm_cleanup();

// Compile FASM source into the persistent temp buffer.
// Returns the output size in bytes, or -1 with FASM's reason in `error` (nothing is
// printed: a refused probe can be an answer -- an op with no EVEX form -- not a failure).
// The compiled bytes are available at fasm_buffer() until the next fasm_compile call.
// The caller must copy the bytes to its own memory before calling fasm_compile again.
int64_t fasm_compile(const char* source, std::string& error);

// Returns pointer to the compiled output within the persistent temp buffer.
// Valid after a successful fasm_compile() call, invalidated by the next call.
const void* fasm_buffer();

// Assemble one `snippet` as a 64-bit flat binary into `bytes`; false with the FASM error,
// naming the snippet, in `error`. `{vex} <instruction>` (kVexSpelling) gives the VEX encoding of
// an instruction FASM writes only in EVEX: FASM's bytes, re-encoded by vex_of_evex.
bool fasm_assemble(const std::string& snippet, std::vector<uint8_t>& bytes, std::string& error);

// `b` as hex, each byte followed by a space ("66 0F 70 ").
std::string hex_bytes(const std::vector<uint8_t>& b);

}  // namespace prephorm

// Hoist the prephorm:: names into the global namespace at every translation
// unit that includes this header, so the prephorm sources call them
// unqualified (`fasm_compile(...)`).
using prephorm::fasm_init;
using prephorm::fasm_cleanup;
using prephorm::fasm_compile;
using prephorm::fasm_buffer;
using prephorm::fasm_assemble;
using prephorm::hex_bytes;

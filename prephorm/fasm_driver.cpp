#include <prephorm/fasm_driver.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

const char* get_fasm_error_code(int code) {
    switch (code) {
    case -101: return "FASMERR_FILE_NOT_FOUND";
    case -102: return "FASMERR_ERROR_READING_FILE";
    case -103: return "FASMERR_INVALID_FILE_FORMAT";
    case -104: return "FASMERR_INVALID_MACRO_ARGUMENTS";
    case -105: return "FASMERR_INCOMPLETE_MACRO";
    case -106: return "FASMERR_UNEXPECTED_CHARACTERS";
    case -107: return "FASMERR_INVALID_ARGUMENT";
    case -108: return "FASMERR_ILLEGAL_INSTRUCTION";
    case -109: return "FASMERR_INVALID_OPERAND";
    case -110: return "FASMERR_INVALID_OPERAND_SIZE";
    case -111: return "FASMERR_OPERAND_SIZE_NOT_SPECIFIED";
    case -112: return "FASMERR_OPERAND_SIZES_DO_NOT_MATCH";
    case -113: return "FASMERR_INVALID_ADDRESS_SIZE";
    case -114: return "FASMERR_ADDRESS_SIZES_DO_NOT_AGREE";
    case -115: return "FASMERR_DISALLOWED_COMBINATION_OF_REGISTERS";
    case -116: return "FASMERR_LONG_IMMEDIATE_NOT_ENCODABLE";
    case -117: return "FASMERR_RELATIVE_JUMP_OUT_OF_RANGE";
    case -118: return "FASMERR_INVALID_EXPRESSION";
    case -119: return "FASMERR_INVALID_ADDRESS";
    case -120: return "FASMERR_INVALID_VALUE";
    case -121: return "FASMERR_VALUE_OUT_OF_RANGE";
    case -122: return "FASMERR_UNDEFINED_SYMBOL";
    case -123: return "FASMERR_INVALID_USE_OF_SYMBOL";
    case -124: return "FASMERR_NAME_TOO_LONG";
    case -125: return "FASMERR_INVALID_NAME";
    case -126: return "FASMERR_RESERVED_WORD_USED_AS_SYMBOL";
    case -127: return "FASMERR_SYMBOL_ALREADY_DEFINED";
    case -128: return "FASMERR_MISSING_END_QUOTE";
    case -129: return "FASMERR_MISSING_END_DIRECTIVE";
    case -130: return "FASMERR_UNEXPECTED_INSTRUCTION";
    case -131: return "FASMERR_EXTRA_CHARACTERS_ON_LINE";
    case -132: return "FASMERR_SECTION_NOT_ALIGNED_ENOUGH";
    case -133: return "FASMERR_SETTING_ALREADY_SPECIFIED";
    case -134: return "FASMERR_DATA_ALREADY_DEFINED";
    case -135: return "FASMERR_TOO_MANY_REPEATS";
    case -136: return "FASMERR_SYMBOL_OUT_OF_SCOPE";
    case -140: return "FASMERR_USER_ERROR";
    case -141: return "FASMERR_ASSERTION_FAILED";
    default: return "CODE_UNKNOWN";
    }
}

const char* get_fasm_return_code(int code) {
    switch (code) {
    case 0: return "FASM_OK";
    case 1: return "FASM_WORKING";
    case 2: return "FASM_ERROR";
    case -1: return "FASM_INVALID_PARAMETER";
    case -2: return "FASM_OUT_OF_MEMORY";
    case -3: return "FASM_STACK_OVERFLOW";
    case -4: return "FASM_SOURCE_NOT_FOUND";
    case -5: return "FASM_UNEXPECTED_END_OF_SOURCE";
    case -6: return "FASM_CANNOT_GENERATE_CODE";
    case -7: return "FASM_FORMAT_LIMITATIONS_EXCEDDED";
    case -8: return "FASM_WRITE_FAILED";
    case -9: return "FASM_INVALID_DEFINITION";
    default: return "CODE_UNKNOWN";
    }
}

namespace prephorm {

// Global handle to FASM.DLL
static HMODULE g_hFasm = NULL;
static fasm_Assemble_t g_fasm_Assemble = NULL;

// Persistent temp buffer for FASM assembly output.
// Allocated once at init, reused for every fasm_compile call.
static void* g_fasmTempBuffer = NULL;
static const size_t FASM_TEMP_SIZE = 1024 * 1024;

// Initialize FASM.DLL
bool fasm_init() {
    g_hFasm = LoadLibraryA("FASMX64.DLL");
    if (!g_hFasm) {
        std::fprintf(stderr, "[prephorm] Could not load FASMX64.DLL\n");
        return false;
    }

    g_fasm_Assemble = (fasm_Assemble_t)GetProcAddress(g_hFasm, "fasm_Assemble");
    if (!g_fasm_Assemble) {
        std::fprintf(stderr, "[prephorm] Could not find fasm_Assemble function\n");
        FreeLibrary(g_hFasm);
        g_hFasm = NULL;
        return false;
    }

    // Allocate persistent temp buffer for FASM (reused across all compilations).
    // Allocated once and never freed until fasm_cleanup(). Avoids repeated
    // VirtualAlloc/VirtualFree cycles that cause ASan shadow byte conflicts.
    // FASM uses 32-bit internal pointers — the buffer MUST be in the low 2GB.
    if (!g_fasmTempBuffer) {
        for (uintptr_t hint = 0x10000000; hint <= 0x70000000; hint += 0x10000000) {
            g_fasmTempBuffer = VirtualAlloc((LPVOID)hint, FASM_TEMP_SIZE,
                                             MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (g_fasmTempBuffer) break;
        }
        if (!g_fasmTempBuffer) {
            std::fprintf(stderr, "[prephorm] Could not allocate FASM temp buffer in low 2GB\n");
            FreeLibrary(g_hFasm);
            g_hFasm = NULL;
            g_fasm_Assemble = NULL;
            return false;
        }
    }

    return true;
}

// Cleanup FASM.DLL
void fasm_cleanup() {
    if (g_fasmTempBuffer) {
        VirtualFree(g_fasmTempBuffer, 0, MEM_RELEASE);
        g_fasmTempBuffer = NULL;
    }
    if (g_hFasm) {
        FreeLibrary(g_hFasm);
        g_hFasm = NULL;
        g_fasm_Assemble = NULL;
    }
}

// Compile assembly source into the persistent temp buffer.
// Returns output size in bytes, or -1 on error.
// Output bytes are at fasm_buffer(), valid until the next fasm_compile call.
int64_t fasm_compile(const char* source, std::string& error) {
    if (!g_fasm_Assemble) {
        error = "FASM not initialized";
        return -1;
    }

    if (!g_fasmTempBuffer) {
        error = "FASM temp buffer not allocated";
        return -1;
    }

    int result = g_fasm_Assemble(source, g_fasmTempBuffer, (int)FASM_TEMP_SIZE, 100, NULL);

    FASM_STATE* state = (FASM_STATE*)g_fasmTempBuffer;
    if (result != FASM_OK) {
        error = get_fasm_return_code(result);
        if (result == FASM_ERROR)
            error += std::string(" (") + get_fasm_error_code((int)state->error_code) + ")";
        return -1;
    }

    return static_cast<int64_t>(state->output_length);
}

// Returns pointer to compiled output in the persistent temp buffer.
const void* fasm_buffer() {
    if (!g_fasmTempBuffer) return nullptr;
    FASM_STATE* state = (FASM_STATE*)g_fasmTempBuffer;
    return (const void*)(uintptr_t)state->output_data;
}

bool fasm_assemble(const std::string& snippet, std::vector<uint8_t>& bytes, std::string& error) {
    const std::string src = "format binary\nuse64\n" + snippet + "\n";
    std::string why;
    int64_t sz = fasm_compile(src.c_str(), why);
    if (sz < 0) {
        error = "FASM error on `" + snippet + "`: " + why;
        return false;
    }
    const uint8_t* buf = static_cast<const uint8_t*>(fasm_buffer());
    bytes.assign(buf, buf + sz);
    return true;
}

std::string hex_bytes(const std::vector<uint8_t>& b) {
    std::string s;
    char buf[8];
    for (uint8_t x : b) {
        std::snprintf(buf, sizeof(buf), "%02X ", x);
        s += buf;
    }
    return s;
}

}  // namespace prephorm

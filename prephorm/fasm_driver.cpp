#include <prephorm/fasm_driver.h>

#include <inphorm/instr_table.h>   // kVexSpelling

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#endif

// fasm_Assemble: the Windows DLL's entry is Win64-convention (__stdcall is a no-op on x64),
// libfasm.so's System V -- each the platform's own, so one plain pointer type serves both.
typedef int (*fasm_Assemble_t)(const char* source, void* memory, int memory_size, int passes_limit, void* display_pipe);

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

static fasm_Assemble_t g_fasm_Assemble = NULL;

// Persistent temp buffer for FASM assembly output.
// Allocated once at init, reused for every fasm_compile call.
static void* g_fasmTempBuffer = NULL;
static const size_t FASM_TEMP_SIZE = 1024 * 1024;

// The platform's half: load the library, find fasm_Assemble, and the scratch buffer below
// 2 GB (FASM keeps 32-bit pointers to it). Allocated once and never freed until
// fasm_cleanup(): repeated VirtualAlloc/VirtualFree cycles caused ASan shadow byte conflicts.
#ifdef _WIN32
static HMODULE g_fasmLib = NULL;
static const char* const kFasmLib = "FASMX64.DLL";   // beside prephorm.exe (Directory.Build.targets)

static bool fasm_load() {
    g_fasmLib = LoadLibraryA(kFasmLib);
    if (!g_fasmLib) return false;
    g_fasm_Assemble = (fasm_Assemble_t)GetProcAddress(g_fasmLib, "fasm_Assemble");
    return true;
}
static void fasm_unload() {
    if (g_fasmLib) FreeLibrary(g_fasmLib);
    g_fasmLib = NULL;
}
static void* low_buffer() {
    for (uintptr_t hint = 0x10000000; hint <= 0x70000000; hint += 0x10000000)
        if (void* p = VirtualAlloc((LPVOID)hint, FASM_TEMP_SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)) return p;
    return NULL;
}
static void free_low_buffer(void* p) { VirtualFree(p, 0, MEM_RELEASE); }
#else
static void* g_fasmLib = NULL;
static const char* const kFasmLib = "libfasm.so";   // beside prephorm, found through its $ORIGIN runpath

static bool fasm_load() {
    g_fasmLib = dlopen(kFasmLib, RTLD_NOW);
    if (!g_fasmLib) {
        std::fprintf(stderr, "[prephorm] %s\n", dlerror());
        return false;
    }
    g_fasm_Assemble = (fasm_Assemble_t)dlsym(g_fasmLib, "fasm_Assemble");
    return true;
}
static void fasm_unload() {
    if (g_fasmLib) dlclose(g_fasmLib);
    g_fasmLib = NULL;
}
static void* low_buffer() {
    void* p = mmap(NULL, FASM_TEMP_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
static void free_low_buffer(void* p) { munmap(p, FASM_TEMP_SIZE); }
#endif

bool fasm_init() {
    if (!fasm_load()) {
        std::fprintf(stderr, "[prephorm] Could not load %s\n", kFasmLib);
        return false;
    }
    if (!g_fasm_Assemble) {
        std::fprintf(stderr, "[prephorm] Could not find fasm_Assemble in %s\n", kFasmLib);
        fasm_unload();
        return false;
    }
    if (!g_fasmTempBuffer) g_fasmTempBuffer = low_buffer();
    if (!g_fasmTempBuffer) {
        std::fprintf(stderr, "[prephorm] Could not allocate FASM temp buffer in low 2GB\n");
        fasm_unload();
        g_fasm_Assemble = NULL;
        return false;
    }
    return true;
}

void fasm_cleanup() {
    if (g_fasmTempBuffer) free_low_buffer(g_fasmTempBuffer);
    g_fasmTempBuffer = NULL;
    fasm_unload();
    g_fasm_Assemble = NULL;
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

// The three-byte-VEX encoding of the unmasked 128- or 256-bit full-vector instruction `b` holds
// in EVEX, its registers all below 16; "" when it was re-encoded in place, else why it was not.
// The prefixes carry the same fields (Intel SDM vol. 2A, 2.3.5 and 2.7.1) and the opcode, ModR/M
// and SIB are shared. A displacement differs: EVEX counts its disp8 in vectors, VEX in bytes, so
// it is written again in the shorter form that holds it.
static std::string vex_of_evex(std::vector<uint8_t>& b) {
    if (b.size() < 6 || b[0] != 0x62) return "not an EVEX encoding";
    const uint8_t p0 = b[1], p1 = b[2], p2 = b[3], modrm = b[5];
    const uint8_t map = p0 & 0x07, length = (p2 >> 5) & 0x03;
    if (map != 2 && map != 3) return "an opcode map other than 0F38 and 0F3A";
    if ((p2 & 0x97) != 0) return "a mask, zeroing, broadcast or rounding";
    if (length > 1) return "a 512-bit form";
    const uint8_t mod = modrm >> 6, rm = modrm & 7;
    // R', V' and, for a register r/m, X are the registers' fifth bits, stored inverted.
    if (!(p0 & 0x10) || !(p2 & 0x08) || (mod == 3 && !(p0 & 0x40))) return "a register above 15";

    std::vector<uint8_t> out = {0xC4, static_cast<uint8_t>((p0 & 0xE0) | map),
                                static_cast<uint8_t>((p1 & 0xF8) | (length << 2) | (p1 & 0x03)), b[4], modrm};
    size_t at = 6;
    if (mod != 3 && rm == 4) out.push_back(b.at(at++));   // SIB
    if (mod == 1 || mod == 2) {
        int32_t disp = 0;
        if (mod == 1) {
            disp = static_cast<int8_t>(b.at(at)) * (16 << length);
            at += 1;
        } else {
            if (b.size() < at + 4) return "a displacement cut short";
            std::memcpy(&disp, b.data() + at, 4);
            at += 4;
        }
        const bool disp8 = disp >= INT8_MIN && disp <= INT8_MAX;
        out[4] = static_cast<uint8_t>((modrm & 0x3F) | (disp8 ? 0x40 : 0x80));
        const uint8_t* d = reinterpret_cast<const uint8_t*>(&disp);
        out.insert(out.end(), d, d + (disp8 ? 1 : 4));
    }
    out.insert(out.end(), b.begin() + static_cast<std::ptrdiff_t>(at), b.end());   // the rest: disp32 of a bare address, imm8
    b = std::move(out);
    return "";
}

bool fasm_assemble(const std::string& snippet, std::vector<uint8_t>& bytes, std::string& error) {
    constexpr size_t kSpellingLen = sizeof(kVexSpelling) - 1;
    if (snippet.compare(0, kSpellingLen, kVexSpelling) == 0) {
        if (!fasm_assemble(snippet.substr(kSpellingLen), bytes, error)) return false;
        const std::string why = vex_of_evex(bytes);
        if (why.empty()) return true;
        error = "`" + snippet + "` has no VEX encoding: " + why;
        return false;
    }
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

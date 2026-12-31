#include <platphorm/symbol_resolve.h>

#include <platphorm/fault_guard.h>   // unwindFrameCatchingFault
#include <platphorm/phorm_asan.h>

#include <cstdio>
#include <cstdint>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#include <dbghelp.h>
#else
#include <dlfcn.h>      // dladdr
#include <unwind.h>     // _Unwind_Backtrace
#endif
#ifdef _WIN32

static std::once_flag g_symInitOnce;
static bool g_symInitOk = false;

// DbgHelp's entry points, looked up when the first symbol is wanted. Not imported: the loader
// would map DbgHelp into every AOT executable before main, about 2 ms of a run that names no
// symbol (an empty C program: 5.3 ms, importing it 7.2).
static decltype(&SymSetOptions) g_symSetOptions = nullptr;
static decltype(&SymInitialize) g_symInitialize = nullptr;
static decltype(&SymFromAddr) g_symFromAddr = nullptr;
static decltype(&SymGetLineFromAddr64) g_symGetLineFromAddr64 = nullptr;

#ifndef PHORM_ASAN_BUILD
// Windows' own DbgHelp, never one beside the executable. False when it cannot be had: a crash
// report then names addresses module+RVA (formatSymbol).
static bool loadDbgHelp() {
    const HMODULE lib = LoadLibraryExW(L"dbghelp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) return false;
    g_symSetOptions = reinterpret_cast<decltype(g_symSetOptions)>(
        reinterpret_cast<void*>(GetProcAddress(lib, "SymSetOptions")));
    g_symInitialize = reinterpret_cast<decltype(g_symInitialize)>(
        reinterpret_cast<void*>(GetProcAddress(lib, "SymInitialize")));
    g_symFromAddr = reinterpret_cast<decltype(g_symFromAddr)>(
        reinterpret_cast<void*>(GetProcAddress(lib, "SymFromAddr")));
    g_symGetLineFromAddr64 = reinterpret_cast<decltype(g_symGetLineFromAddr64)>(
        reinterpret_cast<void*>(GetProcAddress(lib, "SymGetLineFromAddr64")));
    return g_symSetOptions && g_symInitialize && g_symFromAddr && g_symGetLineFromAddr64;
}
#endif

static void ensureSymInit() {
    std::call_once(g_symInitOnce, []() {
#ifdef PHORM_ASAN_BUILD
        // UNDER ASAN, DBGHELP IS ASAN'S. It initialises its own symbolizer LAZILY,
        // the first time it prints a report, and it cannot if this process already
        // holds DbgHelp -- it warns "Failed to initialize DbgHelp! ... the app is
        // already using DbgHelp", then hits a nested bug while reporting and
        // aborts, so every ASan finding would arrive truncated and unsymbolized.
        // It only fires when ASan has something to REPORT: a clean run never
        // touches DbgHelp.
        //
        // Leaving g_symInitOk false costs our own diagnostics only the function
        // NAME: formatModuleRva still renders "<module>+0xRVA" on every path that
        // wanted a symbol, which is resolvable offline. Under ASan that is the
        // right trade, since ASan's own symbolized report is the better artifact.
        g_symInitOk = false;
#else
        // Names are missing from the whole report without DbgHelp: say why, once.
        if (!loadDbgHelp()) {
            std::fprintf(stderr, "[symbols] DbgHelp could not be loaded: error %lu\n", GetLastError());
            return;
        }
        g_symSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES |
                        SYMOPT_UNDNAME | SYMOPT_NO_PROMPTS);
        // DbgHelp lists the system's processes, asking for the list's size first: one started in
        // between fails the call with STATUS_INFO_LENGTH_MISMATCH, and the next try succeeds.
        constexpr DWORD kListGrew = 0xC0000004;
        DWORD error = kListGrew;
        for (int tries = 0; tries < 10 && error == kListGrew; ++tries) {
            g_symInitOk = g_symInitialize(GetCurrentProcess(), nullptr, TRUE) != FALSE;
            error = g_symInitOk ? ERROR_SUCCESS : GetLastError();
        }
        if (!g_symInitOk)
            std::fprintf(stderr, "[symbols] SymInitialize failed: error %lu\n", error);
#endif
    });
}
#endif

#ifdef _WIN32
// "<module>+0xRVA" for an address, or false if it is in no loaded module.
// Shared by the far-displacement path and the no-symbol fallback below, which
// need the identical spelling: a reader comparing two crash lines must not have
// to work out whether two renderings of the same address mean the same place.
bool formatModuleRva(void* addr, char* out, size_t outLen) {
    HMODULE mod = nullptr;
    if (!GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(addr), &mod) || !mod) {
        return false;
    }
    char path[MAX_PATH];
    if (!GetModuleFileNameA(mod, path, MAX_PATH)) return false;
    const char* base = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '\\' || *p == '/') base = p + 1;
    }
    unsigned long long off = reinterpret_cast<uintptr_t>(addr) -
                             reinterpret_cast<uintptr_t>(mod);
    std::snprintf(out, outLen, "%s+0x%llx", base, off);
    return true;
}

// Past this displacement a SymFromAddr hit is not evidence of anything. Without
// private PDBs (every system DLL here) dbghelp matches the nearest EXPORT, and
// the nearest export to an internal function can be arbitrarily far (e.g.
// `fputs+0xb97`, 2,967 bytes past fputs and certainly a different function). A real function that large exists, so the name
// is kept as "nearest", but it stops being printed as though it were the answer.
static const DWORD64 kMaxTrustedSymbolDisp = 0x800;
#else
bool formatModuleRva(void* addr, char* out, size_t outLen) {
    (void)addr;
    if (out && outLen > 0) out[0] = '\0';
    return false;
}
#endif

void formatSymbol(void* addr, char* out, size_t outLen) {
    if (!out || outLen == 0) return;
#ifdef _WIN32
    ensureSymInit();
    if (g_symInitOk) {
        alignas(SYMBOL_INFO) char symBuf[sizeof(SYMBOL_INFO) + MAX_SYM_NAME];
        auto* sym = reinterpret_cast<SYMBOL_INFO*>(symBuf);
        sym->SizeOfStruct = sizeof(SYMBOL_INFO);
        sym->MaxNameLen = MAX_SYM_NAME;
        DWORD64 disp = 0;
        if (g_symFromAddr(GetCurrentProcess(),
                          reinterpret_cast<DWORD64>(addr), &disp, sym)) {
            if (disp <= kMaxTrustedSymbolDisp) {
                std::snprintf(out, outLen, "%s+0x%llx",
                              sym->Name, (unsigned long long)disp);
                return;
            }
            // Too far to trust: lead with the address that IS reliable and label
            // the name as a neighbour rather than an identification.
            char rva[MAX_PATH + 32];
            if (formatModuleRva(addr, rva, sizeof(rva))) {
                std::snprintf(out, outLen, "%s (nearest export %s+0x%llx)",
                              rva, sym->Name, (unsigned long long)disp);
                return;
            }
        }
    }
    // Fall back to module+RVA.
    {
        char rva[MAX_PATH + 32];
        if (formatModuleRva(addr, rva, sizeof(rva))) {
            std::snprintf(out, outLen, "%s", rva);
            return;
        }
    }
#endif
    std::snprintf(out, outLen, "? (0x%016llX)",
                  (unsigned long long)reinterpret_cast<uintptr_t>(addr));
}

bool getSourceLine(void* addr, char* fileOut, size_t fileLen, int* lineOut) {
    if (fileOut && fileLen > 0) fileOut[0] = '\0';
    if (lineOut) *lineOut = 0;
#ifdef _WIN32
    ensureSymInit();
    if (!g_symInitOk) return false;
    IMAGEHLP_LINE64 line{};
    line.SizeOfStruct = sizeof(IMAGEHLP_LINE64);
    DWORD disp = 0;
    if (!g_symGetLineFromAddr64(GetCurrentProcess(),
                                reinterpret_cast<DWORD64>(addr), &disp, &line)) {
        return false;
    }
    if (fileOut && fileLen > 0 && line.FileName) {
        std::snprintf(fileOut, fileLen, "%s", line.FileName);
    }
    if (lineOut) *lineOut = static_cast<int>(line.LineNumber);
    return true;
#else
    (void)addr;
    return false;
#endif
}

#ifdef _WIN32
int captureNativeStack(void** frames, int maxFrames) {
    // Unwound frame by frame rather than by RtlCaptureStackBackTrace, which stops at the
    // first JIT frame: the JIT registers its unwind tables, so RtlLookupFunctionEntry finds
    // them. A frame with none is a leaf (its return address at [RSP]); a faulting unwind
    // (bad unwind data) ends the walk where it is.
    CONTEXT uc;
    RtlCaptureContext(&uc);
    int n = 0;
    while (n < maxFrames) {
        DWORD64 imageBase = 0;
        PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(uc.Rip, &imageBase, nullptr);
        if (!unwindFrameCatchingFault(&uc, rf, imageBase)) break;
        if (uc.Rip == 0) break;
        frames[n++] = reinterpret_cast<void*>(uc.Rip);
    }
    return n;
}

void* moduleBaseOf(void* addr) {
    PVOID base = nullptr;
    return RtlPcToFileHeader(addr, &base) ? base : nullptr;
}
#else
struct NativeStackWalk {
    void** frames;
    int    max;
    int    count;
};

static _Unwind_Reason_Code recordNativeFrame(struct _Unwind_Context* uc, void* arg) {
    auto* walk = static_cast<NativeStackWalk*>(arg);
    if (walk->count >= walk->max) return _URC_END_OF_STACK;
    const uintptr_t ip = _Unwind_GetIP(uc);
    if (ip == 0) return _URC_END_OF_STACK;
    walk->frames[walk->count++] = reinterpret_cast<void*>(ip);
    return _URC_NO_REASON;
}

// Walked by the unwinder this binary links, not glibc's backtrace(), which dlopens its own
// libgcc_s: an AOT image links libgcc statically, so the frames it registers for its Phorm code
// (__register_frame, registerImageEhFrames) are in THIS unwinder's table, and backtrace() stopped
// at the first Phorm frame (the tracker's caller chain of a bad free in an image was empty).
int captureNativeStack(void** frames, int maxFrames) {
    NativeStackWalk walk{frames, maxFrames, 0};
    _Unwind_Backtrace(recordNativeFrame, &walk);
    return walk.count;
}

void* moduleBaseOf(void* addr) {
    Dl_info info;
    return dladdr(addr, &info) ? info.dli_fbase : nullptr;
}
#endif

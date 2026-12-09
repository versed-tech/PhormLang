#include <platphorm/native_library.h>

#include <platphorm/image_run.h>       // phorm_image_bind_externs
#include <platphorm/runtime_flags.h>   // kFfiDebug

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

void* phorm_load_native_library(const char* path) {
#ifdef _WIN32
    // A path (a library found beside its module) resolves ITS dependencies from its own
    // directory too, as a DLL shipped with its companions expects; a bare name keeps the
    // standard search.
    const bool isPath = std::strpbrk(path, "\\/") != nullptr;
    HMODULE handle = isPath ? LoadLibraryExA(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)
                            : LoadLibraryA(path);
    if (!handle) {
        DWORD error = GetLastError();
        std::fprintf(stderr, "LoadLibraryA('%s') failed with error %lu\n", path, error);
    }
    return handle;
#else
    // RTLD_GLOBAL so symbols resolved from one library are visible when a later
    // library depends on them; RTLD_NOW to surface unresolved symbols eagerly.
    void* handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) std::fprintf(stderr, "dlopen('%s') failed: %s\n", path, dlerror());
    return handle;
#endif
}

void* phorm_native_library_symbol(void* library, const char* name) {
    static const bool ffiDebug = kFfiDebug.asBool();
#ifdef _WIN32
    // A MISS IS NOT AN ERROR HERE. Extern resolution is EAGER over every declared symbol
    // -- a run binds them all to build its dispatch table -- while a `from` block quite
    // legitimately declares more than the installed library exports: our raylib bindings
    // cover a newer raylib than the shipped DLL, so 39 symbols miss on every run. The miss
    // installs a trap, and the CALL is where it is reported, with the name.
    void* symbol = reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
    if (!symbol && ffiDebug) {
        DWORD error = GetLastError();
        std::fprintf(stderr, "GetProcAddress('%s') failed with error %lu\n", name, error);
    }
    return symbol;
#else
    // dlsym can legitimately return null (a symbol whose value is 0), so distinguish "not
    // found" via dlerror(), cleared first per the dlsym contract.
    dlerror();
    void* symbol = dlsym(library, name);
    if (const char* err = dlerror()) {
        if (ffiDebug) std::fprintf(stderr, "dlsym('%s') failed: %s\n", name, err);
        return nullptr;
    }
    return symbol;
#endif
}

// Deliberately NO fallback to another library: an unresolved extern is a hard error, and
// the `from` clause must name the correct library for the target OS. Mirrors the
// interpreter, which throws "failed to resolve extern symbol" from its EXTERN dispatch.
extern "C" void phorm_unresolved_extern_trap() {
    std::fprintf(stderr,
        "[FFI] fatal: called an extern function whose `#from \"...\"` library "
        "symbol could not be resolved on this platform. Name the correct library "
        "for this OS in the `#from` clause (no cross-platform fallback is applied).\n");
    std::fflush(stderr);
    std::abort();
}

extern "C" void phorm_image_bind_externs(const PhormImageEntries* entries) {
    const PhormImageEntries& e = *entries;
    std::unordered_map<std::string, void*> libraries;
    for (uint64_t i = 0; i < e.externCount; ++i) {
        const PhormImageExtern& x = e.externs[i];
        auto lib = libraries.find(x.library);
        if (lib == libraries.end())
            lib = libraries.emplace(x.library, phorm_load_native_library(x.library)).first;
        void* addr = lib->second ? phorm_native_library_symbol(lib->second, x.symbol) : nullptr;
        e.dispatch[x.funcId] = addr ? addr : reinterpret_cast<void*>(&phorm_unresolved_extern_trap);
    }
}

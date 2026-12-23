#pragma once

// ============================================================================
// AOT image -- the program's own code as an object file, linked by the host linker.
// ============================================================================
//
// The program compiles exactly as for a JIT run, through
// emitFunction; the bytes go into one code section instead of the CodeCache, and each fixup
// becomes a relocation instead of an address. The host linker then links that object with the
// C runtime and platphorm into a console executable: a COFF object on Windows and an ELF one on
// Linux, linked by the toolchain that built this compiler (below).

#include <objphorm/object_file.h>

#include <transphorm/aot_library_manifest.h>
#include <transphorm/aot_subsystem.h>
#include <transphorm/ISymbol.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct IR;
struct CallableInfo;
class CallableRegistry;
struct TypeInfo;
class TypeRegistry;

// The toolchain that links an image is the one that built this compiler, since the runtime's
// libraries beside it are that toolchain's: MSVC's (link.exe, `.lib` archives, the Windows SDK)
// when MSVC or clang-cl built it, otherwise a GNU-style compiler driver (gcc or clang, linking
// with ld or lld, `lib*.a` archives, `ar`) -- on Linux, and on Windows under MinGW.
#if defined(_MSC_VER)
#define PHORM_AOT_MSVC_TOOLCHAIN 1
#else
#define PHORM_AOT_MSVC_TOOLCHAIN 0
#endif

// What the link produces: an executable, which runs `main`, or a shared library (a `.dll`),
// which has no `main` and exports C entry points.
enum class AotOutputKind : uint8_t { Executable, SharedLibrary };

// One C entry point of a shared library: its C name, the function it enters, and its parameters'
// names as the module wrote them (the C header's prototype uses them).
struct AotExport {
    std::string          name;
    const CallableInfo*  callable;
    std::vector<ISymbol> paramNames;
};


// The object for every function `ir` runs, imported modules' included, with its rodata, its
// global block and its dispatch table, plus `phorm_image_entries`, the table the runtime's C
// main (platphorm/image_main.cpp) runs: main, the module hooks, the dispatch table, the externs
// to bind at startup, the frame destructors and (SysV) the unwind frames. The program's main is
// `phorm_main`; every other function keeps its qualified call name (file-local), and a call to
// an intrinsic is a call to its native's symbol. Throws for anything the image does not carry,
// naming what it needed. `linksCompiler` says the program calls the compiler at run time
// (compile, comptime reflection: the natives marked inCompiler), so its link needs transphorm.
//
// `sharedModule` empty: an executable. Otherwise a shared library of that module, whose
// exported functions (aotSharedExports) are its C entry points: each enters through a guard
// stub that initializes the library on its first call (image_library.cpp), and
// `<module>_init` / `<module>_shutdown` are exported beside them.
// What of the runtime an image's link brings in: platphorm and
// the C runtime; the C runtime alone; or nothing, for an image whose code refers to nothing
// outside itself.
enum class AotRuntime : uint8_t { Full, CrtOnly, None };

struct AotObject {
    ObjectFile object;
    bool linksCompiler = false;
    std::vector<std::string> archives;   // the static libraries it links
    std::vector<std::string> exports;    // a shared library's exported symbols
    AotRuntime runtime = AotRuntime::Full;
};
AotObject buildAotObject(IR& ir, ISymbol sharedModule);

// The C entry points of a shared library of `module`: each function it exports, under its own
// name. Every one must be C-callable, so this throws, naming each export that is not and why: a
// parameter or return that is not a C type, an operator, a constructor
// or destructor, a generic, or two exports of one name. A struct C places differently from
// Phorm crosses through the export's thunk (the image's). Called on the program `ir` that imports
// the module, before its pipeline (the exports are the closure's roots) and again by the image.
std::vector<AotExport> aotSharedExports(const IR& ir, ISymbol module);

// The F(addr) site each of `ex`'s function_ptr parameters binds through, in parameter order:
// the one registered for it, or a new one. The link barrier asks first, so the sites are among
// the program's numbered ids; the image asks again and gets the same sites.
std::vector<CallableInfo*> aotExportFnPtrSites(CallableRegistry& callables, const AotExport& ex);

// The names a static library's code reaches the dispatch table by, in the order the image numbers
// them: the ids and slots its manifest asks for, its charging versions' when `charging`, then each
// frame's body and destructor. The link barrier counts each registered one live.
std::vector<const std::string*> aotLibraryTableNames(const AotLibraryManifest& m, bool charging);

// Why a value of `t` cannot cross a C boundary, or empty when it can (a struct's `field` may be
// a fixed array). The rule aotSharedExports applies, shared with the C header (aot_c_header.h).
std::string aotWhyNotCType(const TypeRegistry& types, const TypeInfo* t, bool field);

// A static library's object: what `ir` -- the compile of `module` on
// its own -- owns: its functions, the specializations and inline copies its code reaches (named
// `<module>$<name>`, so two libraries' copies never meet), its rodata, its global block
// `phorm_globals$<module>`, and its hooks. Whatever it does not own is a symbol the final image
// defines, and `manifest` lists them, so the image knows what to provide.
//
// `charging`: `ir` is the module's charging build (actor_charging.h),
// and the object holds only its charging versions. The module's global block stays the module
// object's, addressed by symbol, and what this object needs goes in manifest.charging, apart
// from the module's own.
ObjectFile buildAotLibraryObject(IR& ir, ISymbol module, bool charging, AotLibraryManifest& manifest);

// Builds `module`'s library object -- and, with `chargingIr`, its charging versions as a second
// member -- and archives them as `archive` (a `.lib` or `.a`), the objects beside it. Returns
// what the image linking it must provide.
AotLibraryManifest writeAotLibrary(IR& ir, IR* chargingIr, ISymbol module,
                                   const std::filesystem::path& archive);

// Builds the object and links it into `exe` (linkAotObject). A Windows image declares UTF-8 as its
// code page.
void writeAotImage(IR& ir, const std::filesystem::path& exe, AotSubsystem subsystem);

// Builds `module`'s shared library object and links it into `library` (a `.dll`, with its
// import library `.lib` beside it).
void writeAotSharedLibrary(IR& ir, ISymbol module, const std::filesystem::path& library);

// The link half of writeAotImage, for any object: written beside `out` (same stem, `.obj` /
// `.o`) in the host's format, linked with the C runtime and platphorm from beside this
// compiler, plus the compiler's libraries when `linksCompiler`, plus the static libraries in
// `archives`, plus --flag linker-args, as a `subsystem` executable or, for `kind`
// SharedLibrary, as a shared library exporting `exports` (the subsystem then unused). On Linux
// the C++ runtime is static unless --flag aot-static-cxx-runtime=0. `runtime` below Full drops
// platphorm (CrtOnly) or the C runtime too (None) -- a shared library only. Throws when the
// linker cannot be found or fails, with its report.
void linkAotObject(const ObjectFile& object, bool linksCompiler,
                   const std::vector<std::string>& archives,
                   const std::vector<std::string>& exports, const std::filesystem::path& out,
                   AotOutputKind kind, AotSubsystem subsystem, AotRuntime runtime);

// Runs `argv` to completion (argv[0] a path, or on POSIX a bare name searched on PATH) with
// this process's stdin. Its stdout -- and its stderr too when `alsoStderr` -- goes to
// `captured` when non-null, else to this process's. Returns the exit code (on POSIX a signal
// reads as 128 + its number). How the linker runs, and how a test runs the image it built.
int runProcess(const std::vector<std::string>& argv, std::string* captured, bool alsoStderr);

#if !PHORM_AOT_MSVC_TOOLCHAIN
// The compiler driver a GNU-style link runs, with the arguments that lead every command line it
// gets (clang's target and linker under MinGW): --flag linker when given, else on Linux `cc` on
// PATH, else under MinGW the driver that built this compiler, or one of its name on PATH when that
// one is gone. Also what a test compiles C with.
std::vector<std::string> aotDriverCommand();
#endif

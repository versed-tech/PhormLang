// The phorm command: run a script or inline code, compile a module, or build an executable or
// library ahead of time. `phorm --help` (printUsage) lists the forms.

#include <platphorm/actor_io_stats.h>    // --flag actor-io-stats: worker threads' heap calls
#include <platphorm/alloc_sites.h>       // --flag alloc-sites: the replacement operator new below
#include <platphorm/allocator.h>          // PhormAllocator: the replacement operator new's heap
#include <platphorm/cpu_features.h>       // dump-cpu
#include <platphorm/flag_registry.h>
#include <platphorm/image_run.h>         // phorm_exit_status
#include <platphorm/phorm_asan.h>         // PHORM_ASAN_BUILD: operator new stays on the CRT
#include <platphorm/runtime_flags.h>     // kJit: the interpreter's instruments select it
#include <platphorm/runtime_helpers.h>   // phorm_dump_allocs / phorm_live_alloc_count (PHORM_DUMP_ALLOCS)

#include <transphorm/build_settings.h>     // list-pmods
#include <transphorm/comptime_defines.h>
#include <transphorm/execution_stats.h>
#include <transphorm/irgen.h>              // g_dump_ir / g_dump_trace / g_expand_macros / g_norun
#include <transphorm/keyword_registry.h>   // --list-keywords
#include <transphorm/module_format.h>
#include <transphorm/module_loader.h>
#include <transphorm/module_reader.h>         // dump-pmod
#include <transphorm/phorm_flags.h>        // kDumpAllocs
#include <transphorm/phorm_runtime.h>
#include <transphorm/read_file.h>
#include <transphorm/target_isa.h>
#include <transphorm/type_registry.h>      // --list-keywords: the primitive types
#include <transphorm/wasm.h>

#include <phorm/phorm_version.h>         // kPhormVersion: --help, --version

#include <new>
#include <iostream>
#include <filesystem>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#ifdef PHORM_HEAP_STATS
#include <transphorm/compile_timing.h>   // heapStatsOn / noteHeapOp: per-thread heap counts for the Load split
#if defined(_MSC_VER)
#include <intrin.h>           // __rdtsc
#else
#include <x86intrin.h>        // __rdtsc
#endif
#endif
#ifdef _MSC_VER
#pragma warning(disable: 4996)  // getenv deprecation warning
#endif

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

extern Flag kDumpCpu;   // phorm_flags.cpp: print the CPU's features and exit
extern Flag kIsa;
extern Flag kVectorWidth;

// The driver selects the backend. Wasm never publishes native cache entries.
static Flag kTarget{"target", FlagTier::Stable, CacheImpact::RuntimeOnly, "x86_64",
                    "output architecture: x86_64 (default) or wasm64 (experimental library)"};

// Replacement global allocation functions: the standard ones, plus the sampled
// allocation-site record (`--flag alloc-sites=N`, platphorm/alloc_sites.h). The
// executable defines them because a program may define them exactly once. Off, the
// cost is one relaxed load. The nothrow forms call these by the standard's
// default definitions; the align_val_t forms keep their own pairing, untracked.
//
// `-DPHORM_HEAP_STATS` adds the cycles spent inside malloc/free to the Load split's heap
// columns (compile_timing.h), while compile timings are on. Without it none of that exists.
//
// They allocate from PhormAllocator, the Phorm heap's allocator: the CRT heap was ~30% of a cold
// compile's CPU. An ASan build stays on the CRT, whose allocations ASan intercepts to place its
// redzones. A request is rounded up to 16 bytes, the alignment operator new owes (the slots of
// such classes are 16-aligned). A pointer outside the allocator's segments reaching delete --
// malloc'd memory freed as new'd -- is refused by the free itself, never read as a block header.
void* compilerHeapAlloc(std::size_t size) {
#ifdef PHORM_ASAN_BUILD
    return std::malloc(size ? size : 1);
#else
    return phorm_allocator_alloc(size ? (size + 15) & ~std::size_t(15) : 16);
#endif
}
void compilerHeapFree(void* p) {
#ifdef PHORM_ASAN_BUILD
    std::free(p);
#else
    try {
        phorm_allocator_free(p);
    } catch (const std::exception& e) {
        // Printed here: this leaves a noexcept operator delete, which ends the process.
        std::fprintf(stderr, "operator delete: %p was not allocated by operator new (%s)\n", p, e.what());
        throw;
    }
#endif
}

void* operator new(std::size_t size) {
#ifdef PHORM_HEAP_STATS
    uint64_t heapT0 = compile_timing::heapStatsOn() ? __rdtsc() : 0;
#endif
    void* p = compilerHeapAlloc(size);
#ifdef PHORM_HEAP_STATS
    if (heapT0) compile_timing::noteHeapOp(true, __rdtsc() - heapT0, size);
#endif
    if (!p) throw std::bad_alloc();
    if (phorm_alloc_sites_active()) phorm_alloc_site_record(p, size);
    if (ioStatsKnownOn()) phorm_io_stats_note_heap(true);
    return p;
}
void operator delete(void* p) noexcept {
    if (p && phorm_alloc_sites_active()) phorm_alloc_site_forget(p);
    if (p && ioStatsKnownOn()) phorm_io_stats_note_heap(false);
#ifdef PHORM_HEAP_STATS
    uint64_t heapT0 = (p && compile_timing::heapStatsOn()) ? __rdtsc() : 0;
#endif
    compilerHeapFree(p);
#ifdef PHORM_HEAP_STATS
    if (heapT0) compile_timing::noteHeapOp(false, __rdtsc() - heapT0, 0);
#endif
}
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void printUsage(std::ostream& out) {
    out << "Phorm " << kPhormVersion << "\n"
        << "Usage: phorm [options] <script.phorm> [program arguments]\n"
        << "       phorm [options] -e <code> [program arguments]\n"
        << "       phorm [options] -c <module.phorm> [-o <module.pmod>]\n"
        << "       phorm [options] --aot <script.phorm> -o <program> [--subsystem windows]\n"
        << "       phorm [options] --aot-static <module.phorm> -o <mod.lib|libmod.a> [--preempt]\n"
        << "       phorm [options] --aot-shared <module.phorm> -o <mod.dll|libmod.so>\n"
        << "       phorm [options] --target wasm64 <module.phorm> -o <module.wasm>\n"
        << "\nModes:\n"
        << "  <script.phorm>   Compile the script and run its main\n"
        << "  -e <code>        Run inline code: a whole program, or statements, which run as main's\n"
        << "                   body with std imported\n"
        << "  -c               Compile a module to a .pmod and run nothing\n"
        << "  --aot            Write an executable instead of running (with -o; linker: --flag linker)\n"
        << "  --subsystem S    With --aot on Windows: console (default) or windows, which opens no console\n"
        << "  --aot-static     Archive a module as a static library\n"
        << "  --preempt        With --aot-static: also archive charging versions, so actors that call\n"
        << "                   into the library are preempted inside it\n"
        << "  --aot-shared     Build a module as a shared library for C callers: its exports, plus\n"
        << "                   <mod>_init and <mod>_shutdown\n"
        << "  --target ARCH    x86_64 (default) or wasm64 (emit a memory64 library with -o)\n"
        << "                   Source modules and concrete exports, no native optimization passes.\n"
        << "\nOptions:\n"
        << "  -O0              What correctness needs and nothing more (the default)\n"
        << "  -O1              Adds cheap local cleanups: constant and copy propagation, dead code,\n"
        << "                   common subexpressions, CFG simplification, peephole\n"
        << "  -O2              Adds loop, memory and code-growing passes: hoisting, strength\n"
        << "                   reduction, unrolling, vectorization\n"
        << "  -o <file>        Output file (with -c, --target wasm64 or the --aot modes)\n"
        << "  --norun          Compile everything, run nothing\n"
        << "  --expand-macros  Print the program after macro expansion and exit\n"
        << "  --flag NAME=VAL  Set a compiler flag; every flag can also be set as PHORM_<NAME> in the\n"
        << "                   environment (dashes as underscores)\n"
        << "  --config FILE    Set flags from a file, one NAME=VAL per line\n"
        << "  --define NAME[=VAL]  Set a compile-time define, which #if and #defined read\n"
        << "  --list-flags     List the flags, their values and what they do (--list-flags-hidden:\n"
        << "                   the debugging ones too)\n"
        << "  --help           This text\n"
        << "  --version        The compiler's version\n"
        << "  --list-keywords  The reserved words, contextual keywords and built-in type names,\n"
        << "                   one 'keyword W', 'contextual W' or 'type W' a line\n"
        << "\nEnvironment:\n"
        << "  PHORM_MODULES_PATH  Directories to find modules in, ';'-separated; when unset, the lib\n"
        << "                      directory beside this program's bin directory\n";
}

// The reserved words, the contextual keywords and the built-in type names, one "keyword W",
// "contextual W" or "type W" a line: the list
// the editor grammars and the language server's completions are generated from
// (tools/editor_grammars.phorm), so none of them keeps its own copy.
void printKeywords(std::ostream& out) {
    for (ISymbol kw : KeywordRegistry::all()) out << "keyword " << kw.c_str() << "\n";
    for (ISymbol kw : KeywordRegistry::contextual()) out << "contextual " << kw.c_str() << "\n";
    for (ISymbol type : TypeRegistry::primitiveTypeNames()) out << "type " << type.c_str() << "\n";
}

Strng readFile(const char* filename) {
    std::string text;
    if (!readWholeFile(filename, /*textMode=*/true, text)) {
        throw std::runtime_error(std::string("Cannot open file: ") + filename);
    }
    return Strng(text.c_str());
}

// `--aot`: write `output` as a `subsystem` executable instead of running main. A null
// `output` runs the program. `--aot-shared`: `sharedModule` names the module file the output
// is a shared library of, and the program only imports it.
struct AotRequest {
    const char* output;
    AotSubsystem subsystem;
    const char* sharedModule;
};

int runSource(const Strng& source, const char* sourceName, OptLevel optLevel,
              const char* sourceFile, const std::vector<std::string>& userArgs,
              const AotRequest& aot) {
    try {
        Runtime rt;
        if (sourceFile) {
            rt.sourcePath = std::filesystem::absolute(sourceFile);
            rt.addModuleSearchPath(rt.sourcePath.parent_path());
        }

        // Build programArgs: args[0] = script name, args[1:] = user args
        rt.programArgs.push_back(sourceName);
        for (const auto& arg : userArgs) {
            rt.programArgs.push_back(arg);
        }

        // Expose argv to os::args() -- readable from module #on_entry hooks
        // (which run in __phorm_init, before main), not just main(argc, argv).
        {
            std::vector<const char*> cargv;
            cargv.reserve(rt.programArgs.size());
            for (const auto& s : rt.programArgs) cargv.push_back(s.c_str());
            phorm_set_program_args(static_cast<int>(cargv.size()), cargv.data());
        }

        rt.codeDumpRequest.kind = kDumpCode.asStr();
        rt.codeDumpRequest.includeImported = kDumpCodeImports.asBool();
        rt.codeDumpRequest.phase = kDumpPhase.asInt();
        if (aot.output) {
            rt.aotOutput = std::filesystem::absolute(aot.output);
            rt.aotSubsystem = aot.subsystem;
        }
        if (aot.sharedModule) {
            const std::filesystem::path module = std::filesystem::absolute(aot.sharedModule);
            rt.addModuleSearchPath(module.parent_path());
            rt.aotSharedModule = ISymbol::intern(module.stem().string());
        }

        g_stats.start();
        // The whole compile routes through the parallel-first driver: run() precompiles
        // the import DAG via precompileImports, then parse/typecheck/IRGen consume it
        // from the store.
        auto result = rt.run(source, optLevel);
        // Compile-timing report when any timing flag is set. PHORM_COMPILE_TIMINGS
        // prints the job-record summary; PHORM_TIMINGS_DETAIL adds per-module /
        // per-function / per-pass detail; PHORM_EMIT_TIMINGS adds the self-emit
        // step breakdown. Gated so normal runs stay quiet.
        //
        // PHORM_TIMINGS_DUMP belongs here too: the JSON writer lives inside
        // printJobTimings, so without it setting only the dump path writes nothing
        // and scripts/gantt.phorm renders whatever stale JSON is on disk. The
        // collection side's gate is `anyTimings` in phorm_runtime.cpp.
        static const bool timingsDumpSet = !kTimingsDump.asStr().empty();
        if (kCompileTimings || kTimingsDetail || kEmitTimings || kGraftTimings ||
            timingsDumpSet) {
            Runtime::printTimings();
        }
        if (!result) {
            return 1;
        }
        if (!rt.codeDumpRequest.kind.empty()) {
            std::fwrite(rt.codeDump().data(), 1, rt.codeDump().size(), stdout);
            return 0;   // main never ran: nothing to report or leak-check
        }
        if (aot.output) return 0;   // likewise: the exe was written, main did not run

        g_stats.report();
        // Leak check at end of run (mirrors conphorm's per-test allocation-tracker
        // dump). By this point rt.run() has executed main AND __phorm_fini,
        // so any live phorm-heap allocation is a leak. Gated behind PHORM_DUMP_ALLOCS
        // so normal runs stay quiet; phorm_dump_allocs() reports "live=0" when clean.
        if (kDumpAllocs) {
            phorm_dump_allocs();
        }
        return static_cast<int>(*result);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

// `--subsystem <console|windows>` at argv[i]: reads the value and advances `i` past it.
// False, reported, for a missing or unknown value.
static bool parseSubsystemArg(int argc, char** argv, int& i, AotSubsystem& out) {
    if (i + 1 >= argc) {
        std::cerr << "Error: --subsystem requires console or windows\n";
        return false;
    }
    const char* value = argv[++i];
    if (strcmp(value, "console") == 0) { out = AotSubsystem::Console; return true; }
    if (strcmp(value, "windows") == 0) { out = AotSubsystem::Windows; return true; }
    std::cerr << "Error: --subsystem takes console or windows, not '" << value << "'\n";
    return false;
}

int runScript(const char* filename, OptLevel optLevel,
              const std::vector<std::string>& userArgs, const AotRequest& aot) {
    try {
        Strng source = readFile(filename);
        return runSource(source, filename, optLevel, filename, userArgs, aot);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

// Check if code is a full program (has a main function declaration):
// matches `function <ws> main <ws> ( ... ) <ws> -> <ws> <ident-char>`.
// Hand-scanned to keep the CLI free of any regex dependency.
static bool isFullProgram(const char* code, size_t len) {
    auto isWs = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    const char* kw = "function";
    const size_t kwLen = 8;
    for (size_t i = 0; i + kwLen <= len; ++i) {
        if (memcmp(code + i, kw, kwLen) != 0) continue;
        size_t p = i + kwLen;
        if (p >= len || !isWs(code[p])) continue;          // require ws after 'function'
        while (p < len && isWs(code[p])) ++p;
        if (p + 4 > len || memcmp(code + p, "main", 4) != 0) continue;
        p += 4;
        while (p < len && isWs(code[p])) ++p;
        if (p >= len || code[p] != '(') continue;
        while (p < len && code[p] != ')') ++p;              // skip param list
        if (p >= len) continue;
        ++p;                                                // consume ')'
        while (p < len && isWs(code[p])) ++p;
        if (p + 2 > len || code[p] != '-' || code[p + 1] != '>') continue;
        p += 2;
        while (p < len && isWs(code[p])) ++p;
        if (p < len && (std::isalnum(static_cast<unsigned char>(code[p])) || code[p] == '_'))
            return true;
    }
    return false;
}

int runInline(const char* code, OptLevel optLevel,
              const std::vector<std::string>& userArgs, const AotRequest& aot) {
    size_t len = strlen(code);

    // If it looks like a full program, run as-is. The user typed a
    // complete program ; they own their imports. No auto-prepend.
    if (isFullProgram(code, len)) {
        return runSource(Strng(code), "<inline>", optLevel, nullptr, userArgs, aot);
    }

    // -e snippet synthesis : when -e wraps a fragment in a synthesized
    // main, prepend `import std;` too, so a typed expression works
    // without one. File invocations still require explicit imports.
    std::string wrapped = "import std;\nfunction main() -> int {\n";
    wrapped += code;
    wrapped += "\nreturn 0;\n}";

    return runSource(Strng(wrapped.c_str()), "<inline>", optLevel, nullptr, userArgs, aot);
}

// `phorm --aot-shared mod.phorm -o mod.dll`: a program that only
// imports the module, compiled as for --aot, written as a shared library whose C entry points
// are the module's exports.
int buildSharedLibrary(const char* moduleFile, const char* output, OptLevel optLevel) {
    const std::string module = std::filesystem::path(moduleFile).stem().string();
    const std::string program = "import " + module + ";\n";
    return runSource(Strng(program.c_str()), moduleFile, optLevel, nullptr, {},
                     AotRequest{output, AotSubsystem::Console, moduleFile});
}

// `phorm -c mod.phorm [-o mod.pmod]`, and `phorm --aot-static mod.phorm -o mod.lib`
// when `archive` is non-null: the module compiled on its own to its pmod
// -- beside the archive, for a library -- and, for a library, what it owns archived too.
int compileModule(const char* filename, const char* outputPath, OptLevel optLevel,
                  const char* archive, bool preempt) {
    try {
        ModuleLoader::clear();

        std::filesystem::path inputPath(filename);
        std::string moduleName = inputPath.stem().string();
        const std::filesystem::path archivePath =
            archive ? std::filesystem::absolute(archive) : std::filesystem::path();
        const std::filesystem::path pmodDir = archive ? archivePath.parent_path() : inputPath.parent_path();
        std::string output = outputPath ? outputPath :
            (pmodDir / getModuleFilename(moduleName, static_cast<int>(optLevel))).string();

        AotLibraryManifest lib;
        if (!compileModuleFile(inputPath, std::filesystem::path(output), optLevel, archivePath,
                               preempt, &lib))
            return 1;

        if (!archive) {
            std::cout << "Compiled " << filename << " -> " << output << "\n";
            return 0;
        }
        std::cout << "Archived " << filename << " -> " << archivePath.string() << " (" << output
                  << "): needs " << lib.required.size() << " functions, " << lib.ids.size()
                  << " ids, " << lib.slots.size() << " slots, " << lib.globals.size()
                  << " other modules' globals from the program\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

int main(int argc, char* argv[]) {
    // Top-level exception firewall. Windows' default `std::terminate` handler
    // does NOT print an uncaught exception's what() message -- the process
    // silently aborts with a raw abnormal exit code (which Git Bash reports as
    // 127, indistinguishable from a segfault). Wrap all of main so ANY thrown
    // diagnostic (unknown flag env var, runtime_error from compilation, etc.)
    // surfaces before we die.
    try {
    // Flag registry: parse --flag/--flags/--list-flags + env, hand the residual
    // argv to the parser below. First thing in main -- flag values must be set
    // before any flag read.
    std::vector<char*> flagResidual = FlagRegistry::instance().init(argc, argv);
    argc = static_cast<int>(flagResidual.size());
    argv = flagResidual.data();

    // Unknown-PHORM_* validation: every PHORM_* read goes through the registry, so
    // a stray/typo'd PHORM_* env var is a hard error, not a silent no-op.
    FlagRegistry::instance().validateEnv(/*asError=*/true);

    // `--flag dump-cpu=1`: what this CPU supports, and nothing else.
    if (kDumpCpu.asBool()) {
        const std::string text = describeCpu(hostCpu());
        std::fwrite(text.data(), 1, text.size(), stdout);
        return 0;
    }

    const auto& target = kTarget.asStr();
    const bool wasm64 = target == "wasm64";
    if (!wasm64 && target != "x86_64") {
        std::cerr << "phorm: unknown target '" << target << "' (expected x86_64 or wasm64)\n";
        return 1;
    }
    kTarget.freeze("the compilation target has already been selected");
    if (wasm64) {
        // compileWasmFile installs its own defines before import discovery.
        if (!kIsa.isDefault() || !kVectorWidth.isDefault()) {
            std::cerr << "phorm: isa and vector-width apply only to --target x86_64\n";
            return 1;
        }
    } else {
        try {
            targetIsa();
            ComptimeDefineRegistry::instance().rebuildFromFlags();
        } catch (const std::exception& e) {
            std::cerr << "phorm: " << e.what() << "\n";
            return 1;
        }
    }

    // Before anything compiles, so the compile's own allocations are sampled.
    phorm_alloc_sites_enable(kAllocSites.asInt());

    // Config flags -> runtime-mode globals. These are plain globals (read per
    // instruction in the interpreter / dump paths), so they can't be flag reads
    // and can't be static-init'd from a flag -- wire them once, here, post-init.
    g_dump_ir = kDumpIr.asBool();
    g_dump_trace = kDumpTrace.asBool();
    g_profiling_enabled = kProfile.asBool();
    // The interpreter's own instruments: the instruction trace and the profiler see only
    // what the interpreter runs, so asking for either selects it, unless the engine was
    // named (`jit=1` beside `profile=1` keeps the JIT, as it always has).
    if ((g_dump_trace || g_profiling_enabled) && !kJit.isOverridden()) {
        kJit.setFromString("0");
        std::cerr << "phorm: " << (g_dump_trace ? "dump-trace" : "profile")
                  << " runs the interpreter: the JIT is off for this run (jit=1 keeps it)\n";
    }
    if (g_profiling_enabled) std::cerr << "[Profiler] Enabled\n";

    // Profiler output path (from --flag profile-output / PHORM_PROFILE_OUTPUT).
    ExecutionStats::initialize();

    // `--flag dump-pmod=FILE`: a module file as text, and nothing else (tools/pmoddiff.phorm).
    if (const std::string pmod = kDumpPmod.asStr(); !pmod.empty()) {
        Runtime rt;
        ModuleReader reader(rt.ctx);
        if (!reader.open(pmod)) {
            std::cerr << "dump-pmod: cannot read " << pmod << ": " << reader.getError() << "\n";
            return 1;
        }
        const std::string text = reader.dumpText(/*bodies=*/true);
        if (text.empty()) {
            std::cerr << "dump-pmod: " << pmod << ": " << reader.getError() << "\n";
            return 1;
        }
        std::fwrite(text.data(), 1, text.size(), stdout);
        return 0;
    }

    // `--flag list-pmods=PATH`: what each compiled module there was built for, and nothing else.
    if (const std::string path = kListPmods.asStr(); !path.empty()) {
        const std::string text = listBuildSettings(path);
        std::fwrite(text.data(), 1, text.size(), stdout);
        return 0;
    }

    // Module search paths are initialized in Runtime::Runtime()

    if (argc < 2) {
        printUsage(std::cerr);
        return 1;
    }
    // Asked for, so on stdout with success; anywhere else on the line they are not options but a
    // program's arguments.
    if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        printUsage(std::cout);
        return 0;
    }
    if (strcmp(argv[1], "--version") == 0) {
        std::cout << "phorm " << kPhormVersion << "\n";
        return 0;
    }
    if (strcmp(argv[1], "--list-keywords") == 0) {
        printKeywords(std::cout);
        return 0;
    }

    // Parse command line arguments
    // Once a script file or -e code is found, remaining args are user arguments.
    bool compileMode = false;
    bool aotMode = false;
    bool aotStaticMode = false;
    bool aotSharedMode = false;
    bool preempt = false;
    bool norun = false;
    // Default O0; `--flag opt-level=N` / PHORM_OPT_LEVEL seeds it, and an
    // explicit -O0/-O1/-O2 below still wins (normal CLI-beats-env precedence).
    // This is the single level the whole process compiles at -- see kOptLevel.
    OptLevel optLevel = OptLevel::O0;
    if (int lvl = kOptLevel.asInt(); lvl >= 0)
        optLevel = static_cast<OptLevel>(lvl > 2 ? 2 : lvl);
    const char* inputFile = nullptr;
    const char* outputFile = nullptr;
    const char* inlineCode = nullptr;
    std::vector<std::string> userArgs;
    AotSubsystem subsystem = AotSubsystem::Console;
    bool subsystemGiven = false;

    int i = 1;
    for (; i < argc; ++i) {
        if (strcmp(argv[i], "-c") == 0) {
            compileMode = true;
        } else if (strcmp(argv[i], "--aot") == 0) {
            aotMode = true;
        } else if (strcmp(argv[i], "--aot-static") == 0) {
            aotStaticMode = true;
        } else if (strcmp(argv[i], "--aot-shared") == 0) {
            aotSharedMode = true;
        } else if (strcmp(argv[i], "--preempt") == 0) {
            preempt = true;
        } else if (strcmp(argv[i], "--subsystem") == 0) {
            if (!parseSubsystemArg(argc, argv, i, subsystem)) return 1;
            subsystemGiven = true;
        } else if (strcmp(argv[i], "-O0") == 0) {
            optLevel = OptLevel::O0;
        } else if (strcmp(argv[i], "-O1") == 0) {
            optLevel = OptLevel::O1;
        } else if (strcmp(argv[i], "-O2") == 0) {
            optLevel = OptLevel::O2;
        } else if (strcmp(argv[i], "-e") == 0) {
            if (i + 1 < argc) {
                inlineCode = argv[++i];
                ++i;  // advance past code string
                break; // remaining args are user args
            } else {
                std::cerr << "Error: -e requires code argument\n";
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 < argc) {
                outputFile = argv[++i];
            } else {
                std::cerr << "Error: -o requires an output filename\n";
                return 1;
            }
        } else if (strcmp(argv[i], "--norun") == 0) {
            norun = true;
        } else if (strcmp(argv[i], "--expand-macros") == 0) {
            g_expand_macros = true;
        } else if (argv[i][0] != '-') {
            inputFile = argv[i];
            ++i;  // advance past input file
            break; // remaining args are user args
        } else {
            std::cerr << "phorm: unknown option " << argv[i] << " (phorm --help lists them)\n";
            return 1;
        }
    }

    // Collect user arguments (everything after script/inline code)
    // but still check for phorm flags like --norun
    for (; i < argc; ++i) {
        if (strcmp(argv[i], "--norun") == 0) {
            norun = true;
        } else if (strcmp(argv[i], "--expand-macros") == 0) {
            g_expand_macros = true;
        } else if ((aotMode || aotStaticMode || aotSharedMode || compileMode || wasm64) &&
                   strcmp(argv[i], "-o") == 0) {
            // `phorm --aot prog.phorm -o prog.exe`: nothing runs, so there are no user args
            // for -o to be mistaken for.
            if (i + 1 >= argc) {
                std::cerr << "Error: -o requires an output filename\n";
                return 1;
            }
            outputFile = argv[++i];
        } else if (aotMode && strcmp(argv[i], "--subsystem") == 0) {
            if (!parseSubsystemArg(argc, argv, i, subsystem)) return 1;
            subsystemGiven = true;
        } else if (aotStaticMode && strcmp(argv[i], "--preempt") == 0) {
            preempt = true;
        } else {
            userArgs.push_back(argv[i]);
        }
    }

    if (norun) {
        g_norun = true;
    }

    if (wasm64) {
        if (aotMode || aotStaticMode || aotSharedMode || compileMode) {
            std::cerr << "Error: --target wasm64 emits a module directly. Omit -c and native --aot options.\n";
            return 1;
        }
        if (!inputFile || !outputFile || !userArgs.empty() || inlineCode ||
            subsystemGiven || preempt || g_expand_macros) {
            std::cerr << "Usage: phorm --target wasm64 module.phorm -o module.wasm\n";
            return 1;
        }
        try {
            return compileWasmFile(inputFile, outputFile, optLevel) ? 0 : 1;
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
            return 1;
        }
    }

    if (aotMode) {
        if (compileMode) {
            std::cerr << "Error: --aot and -c are separate modes\n";
            return 1;
        }
        if (!outputFile) {
            std::cerr << "Error: --aot requires -o <program.exe>\n";
            return 1;
        }
        if (!userArgs.empty()) {
            std::cerr << "Error: --aot does not run the program, so it takes no program arguments\n";
            return 1;
        }
    }
    if (subsystemGiven && !aotMode) {
        std::cerr << "Error: --subsystem names the kind of executable --aot writes\n";
        return 1;
    }
    if (preempt && !aotStaticMode) {
        std::cerr << "Error: --preempt adds actor charging versions to a static library; "
                     "it goes with --aot-static\n";
        return 1;
    }
    if (aotStaticMode) {
        if (aotMode || compileMode || inlineCode) {
            std::cerr << "Error: --aot-static archives one module file; it takes no --aot, -c or -e\n";
            return 1;
        }
        if (!inputFile || !outputFile) {
            std::cerr << "Error: --aot-static requires <module.phorm> -o <library>\n";
            return 1;
        }
        if (!userArgs.empty()) {
            std::cerr << "Error: --aot-static does not run anything, so it takes no program arguments\n";
            return 1;
        }
        return compileModule(inputFile, nullptr, optLevel, outputFile, preempt);
    }
    if (aotSharedMode) {
        if (aotMode || aotStaticMode || compileMode || inlineCode || subsystemGiven) {
            std::cerr << "Error: --aot-shared builds one module file into a shared library; it "
                         "takes no --aot, --aot-static, -c, -e or --subsystem\n";
            return 1;
        }
        if (!inputFile || !outputFile) {
            std::cerr << "Error: --aot-shared requires <module.phorm> -o <library.dll|library.so>\n";
            return 1;
        }
        if (!userArgs.empty()) {
            std::cerr << "Error: --aot-shared does not run anything, so it takes no program arguments\n";
            return 1;
        }
        return buildSharedLibrary(inputFile, outputFile, optLevel);
    }
    const AotRequest aot{aotMode ? outputFile : nullptr, subsystem, nullptr};

    // Handle inline code execution
    if (inlineCode) {
        return phorm_exit_status(runInline(inlineCode, optLevel, userArgs, aot));
    }

    if (!inputFile) {
        std::cerr << "phorm: no script given (phorm --help lists the forms)\n";
        return 1;
    }

    if (compileMode) {
        if (!userArgs.empty()) {
            std::cerr << "Error: -c compiles a module and runs nothing, so it takes no program "
                         "arguments (got '" << userArgs[0] << "')\n";
            return 1;
        }
        return compileModule(inputFile, outputFile, optLevel, nullptr, false);
    } else {
        return phorm_exit_status(runScript(inputFile, optLevel, userArgs, aot));
    }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "phorm: %s\n", e.what());
        return phorm_exit_status(1);
    } catch (...) {
        std::fprintf(stderr, "phorm: unknown exception (non-std::exception)\n");
        return phorm_exit_status(1);
    }
}

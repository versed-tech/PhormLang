#pragma once

// ============================================================================
// Running a compiled image -- the one startup and shutdown order.
// ============================================================================
//
// A complete JIT image (transphorm's runProgramImage) and an AOT executable (image_main.cpp)
// run a program the same way: init, thaw, entry hooks, main(argc, argv), then actor and thread
// shutdown, exit hooks and fini -- the order the interpreter runs. That sequence lives here, once.

#include <cstddef>
#include <cstdint>
#include <functional>

// The native entry points of an image, in the order the run calls them: imported modules first
// in dependency order, the program's own last, except exit and fini, which run in reverse.
// Plain C layout: an AOT object writes this struct as data (aot_image.cpp, by offsetof), so
// every field is 8 bytes and there is no padding to reproduce.
// An extern the image binds at startup: its library's `symbol` into dispatch[funcId], or the
// unresolved-extern trap when it does not resolve (native_library.h).
struct PhormImageExtern {
    uint64_t    funcId;
    const char* library;
    const char* symbol;
};
// A coroutine or actor body's frame destructor, by funcId (phorm_set_frame_dtor).
struct PhormImageFrameDtor {
    uint64_t body;
    uint64_t dtor;
};
// One module's per-thread teardown: its `__tls_dtor` and its slice's base in the block
// (phorm_tls_register_dtor), dependencies first.
struct PhormImageTlsDtor {
    uint64_t funcId;
    uint64_t base;
};
// One of the image's own functions, for the diagnostics: its code, `size` bytes from `start`,
// and its name. An image has no JIT, so without these the allocation tracker, a crash record and
// a leak report named its code by bare address (phorm_set_jit_func_lookup, the hook they ask).
struct PhormImageFunction {
    const void* start;
    uint64_t    size;
    const char* name;
};

struct PhormImageEntries {
    void*        main;
    uint64_t     mainAcceptsArgs;   // 0 or 1
    void* const* init;   uint64_t initCount;
    void* const* thaw;   uint64_t thawCount;
    void* const* entry;  uint64_t entryCount;
    void* const* exit;   uint64_t exitCount;
    void* const* fini;   uint64_t finiCount;
    // An AOT image's dispatch table (funcId -> entry), published before init with its externs
    // bound and its frame destructors registered. Null for a JIT run, which published its own.
    void**                     dispatch;   uint64_t dispatchCount;
    const PhormImageExtern*    externs;    uint64_t externCount;
    const PhormImageFrameDtor* frameDtors; uint64_t frameDtorCount;
    // The per-thread block (tls_runtime.h): its size, armed before init, and each module's
    // destructor. Zero for a program with no threadlocals.
    uint64_t                   tlsBlockSize;
    const PhormImageTlsDtor*   tlsDtors;   uint64_t tlsDtorCount;
    // The `F(addr)` cast sites (foreign_bind.h), by funcId, each trapping until bound. A further
    // distinct address through one site mints a slot past dispatchCount, up to the table's
    // fixed capacity: the code bakes its base, so it cannot move to grow.
    const uint64_t*            foreignSites; uint64_t foreignSiteCount;
    uint64_t                   dispatchCapacity;
    // SysV only: the unwind frames, registered before init as a JIT run registers its own --
    // the image's own blob, then one per static library it links, each
    // every function's CIE+FDE pair and the zero terminator. Empty on Win64, whose image and
    // libraries carry .pdata instead.
    const void* const*         ehFrames;   uint64_t ehFrameCount;
    // Every flag the compiler that built this image knows, as flagNameHash values, sorted: an
    // image links only the runtime's flags, and these let it tell the compiler's (skipped) from
    // a typo (FlagRegistry::setForeignFlagNames) without carrying every name's text.
    const uint64_t*            flagNameHashes; uint64_t flagNameHashCount;
    // A shared library's module name, for its diagnostics; null in an executable, which has
    // `main` instead.
    const char*                libraryName;
    // The optional startup steps, each set only by an image that has the thing it binds, so
    // that image alone links the runtime code it needs: the
    // externs (phorm_image_bind_externs) and the F(addr) sites (phorm_image_bind_foreign_sites).
    // Null with a zero count; a nonzero count with a null step is refused at startup.
    void (*bindExterns)(const PhormImageEntries*);
    void (*bindForeignSites)(const PhormImageEntries*);
    // The image's own functions, ascending by start, for the diagnostics' symbol lookup (a
    // library it links is not among them: its manifest has no code sizes).
    const PhormImageFunction*  functions;  uint64_t functionCount;
    // The x86-64 level the image's code was compiled at (3 or 4): its preserving thunk's frame,
    // so the fiber stacks' danger margin (phormRaiseStackDangerLevel) before anything runs.
    uint64_t                   isaLevel;
};
static_assert(sizeof(PhormImageEntries) == 34 * 8, "PhormImageEntries is laid out as data");
static_assert(sizeof(PhormImageFunction) == 3 * 8, "PhormImageFunction is laid out as data");
static_assert(sizeof(PhormImageTlsDtor) == 2 * 8, "PhormImageTlsDtor is laid out as data");
static_assert(sizeof(PhormImageExtern) == 3 * 8, "PhormImageExtern is laid out as data");
static_assert(sizeof(PhormImageFrameDtor) == 2 * 8, "PhormImageFrameDtor is laid out as data");

// The run-end steps of the runtimes a program may not use, registered by each runtime the first
// time it starts, so the run reaches them only through these and names neither: an image that
// never spawns an actor or a thread links neither runtime. Unregistered is exactly the
// not-started case, where each step had nothing to do.
// Idempotent; safe from any thread. Each takes (fatal, budgetMs) and returns how many
// of its workers or threads are still running Phorm when it returns (always 0 when not
// fatal, since that path waits for them).
void phorm_register_actor_shutdown(int (*shutdown)(bool fatal, int budgetMs));
void phorm_register_thread_shutdown(int (*shutdown)(bool fatal, int budgetMs));

// Stop the runtimes at the end of a run and run `exitHooks` (the #on_exit hooks) once. Normal:
// wait for the actors, then the threads (an actor can spawn one), then the hooks, which so see
// the program quiet. Fatal (a panic escaping main): kill the actors, run the hooks -- where a
// module asks its own threads to stop -- then give the threads the rest of one `fatal-stop-ms`
// budget. Returns how many are still running; when nonzero, says so on stderr and counts the run
// (phorm_teardown_kept_memory_runs), and the caller must skip global teardown and keep the
// program's memory, since their bodies can still reach all of it.
// `mainResult` is what main returned, recorded before the hooks run so they can read it
// (phorm_main_result); a fatal stop passes kPhormFatalMainResult.
int phorm_stop_runtimes(bool fatal, int mainResult, const std::function<void()>& exitHooks);
// The main result a fatal stop records: main did not return, and the host exits with 1.
constexpr int kPhormFatalMainResult = 1;
// What main returned, for an #on_exit hook (the __main_result intrinsic): 0 until a run's stop
// records it, so it reads 0 anywhere before main has returned or failed.
extern "C" int phorm_main_result();
// How many fatal stops in this process left something running. A run compares it before and
// after to learn whether it must keep its memory; a host that exits with it nonzero should leave
// with std::_Exit after flushing, not through static destructors the stragglers may be using.
uint64_t phorm_teardown_kept_memory_runs();
// What a host's main returns with `rc`: `rc` itself, unless a run in this process kept its memory
// for stragglers -- then every C stream is flushed and the process leaves with std::_Exit(rc)
// instead, since exit() would run static destructors those stragglers may still be using.
int phorm_exit_status(int rc);

// Under run-phases, one stderr line naming `what` with the milliseconds since process start: the
// run's boundaries (compile, init, main, each runtime's stop, teardown, exit), so a slow run says
// which part was slow. `what` is a static name.
void phorm_run_phase(const char* what);
// Likewise the fiber fault handler's removal, registered when it is installed: a shared
// library's shutdown takes the handler out, since the library may be unloaded after it.
void phorm_register_fault_handler_removal(void (*remove)());
void phorm_remove_fault_handler();
// Likewise the fiber frame cleanup an AOT image's C++ throw runs first (Linux, cxa_throw_wrap.cpp),
// registered with the fault handler: no fiber exists before it is installed, so a throw in an
// image that never made one has nothing to clean and links no fiber code.
void phorm_register_throw_cleanup(void (*cleanup)());
void phorm_run_throw_cleanup();

// The optional startup steps an AOT image names in its entries table. C names, since the
// image's object refers to them by symbol.
extern "C" {
// Each extern bound to its library's symbol, or to the unresolved-extern trap (native_library.cpp).
void phorm_image_bind_externs(const PhormImageEntries* entries);
// Each F(addr) site set to trap until the program binds it, the image's slots made the bind
// target, and the dispatch table's growth bounded by its capacity (foreign_bind.cpp).
void phorm_image_bind_foreign_sites(const PhormImageEntries* entries);
}

// One step of program shutdown. On the fatal path (a panic or an exception escaping main) its
// exception is reported and swallowed, so the first error stays the one reported and the
// remaining steps still run; on the normal path it propagates.
void runShutdownStep(bool fatal, const char* what, const std::function<void()>& step);

// One run of an image: its entries, and whether its exit hooks and fini have run -- each once,
// whichever of the normal and the fatal path gets there first.
struct ImageRun {
    const PhormImageEntries* entries;
    bool exitRan = false;
    bool finiRan = false;
    // phorm_image_stop is once-only: the panic hook at the throw site and the guard that
    // unwinds main both reach it, and a second stop would find a detached straggler already
    // gone from the registry and run the fini it was skipped for.
    bool stopRan = false;
};

// The first half of a run: an AOT image's dispatch table made live (when `entries` has one),
// then the init, thaw and entry hooks.
void phorm_image_start(const PhormImageEntries& entries);

// The second half: phorm_stop_runtimes, then the exit hooks and the fini -- the fini skipped
// when something is still running. `fatal` also reports and swallows each step's exception.
// `mainResult` as phorm_stop_runtimes takes it.
void phorm_image_stop(ImageRun& run, bool fatal, int mainResult);

// Run `entries` to the end. `argv` (argc entries) reaches main only when it takes arguments.
// A panic or exception escaping main still runs the exit hooks and fini (once). Returns main's
// value.
int64_t phorm_run_image(const PhormImageEntries& entries, int argc, const char* const* argv);

// ---- An AOT shared library (image_library.cpp) ----
//
// SQLite's model: nothing Phorm runs in DllMain (the loader lock forbids loading libraries and
// joining threads). The library exports `<module>_init`, which calls phorm_library_init and is
// safe to call any number of times, and every export enters through a guard stub that tests
// phorm_library_ready -- one load and a predicted branch -- and otherwise takes
// phorm_library_enter, which initializes on the first call.
extern "C" {
// Nonzero once the library is initialized. A byte the stubs read with a plain load.
extern volatile uint8_t phorm_library_ready;
// The externs bound, the per-thread block armed, the module hooks run: 0, or 1 with the reason
// on stderr. Repeated calls after success return 0.
int phorm_library_init();
// Wait for the actors, join the threads, run the exit hooks and fini. After it, an export
// call ends the process with a report: the library cannot be initialized again.
void phorm_library_shutdown();
// A stub's slow path: initialize (ending the process with a report if that fails), then give
// the calling thread its per-thread block. The stub has saved the argument registers.
void phorm_library_enter();
}

#pragma once

// ============================================================================
// Runtime Helper Functions (extern "C")
// ============================================================================
//
// Pure C functions callable from both the interpreter (via intrinsic wrappers)
// and JIT-compiled code (via direct call to function address).
//
// These have no dependency on ExecutionContext, CPUState, or TypeRegistry.

#include <cstdint>
#include <cstddef>
#include <cstdio>     // DISPATCH_TRACE (temporary)
#include <cstdlib>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Stack headroom
// ============================================================================
//
// Bytes of stack left below the caller's frame on the CURRENT thread.
//
// For the compiler's recursion guards. A fixed DEPTH limit cannot work here:
// measured capacity for nested calls is ~193 in Release but ~55 under ASan
// (frames inflate 3-13x), and conphorm.exe links a 16 MiB stack where phorm.exe
// gets the 1 MiB default -- so any constant either fires far too late in one
// config or rejects valid code in another. Measuring real headroom adapts to all
// of that for free: fatter frames simply consume the budget faster, so the guard
// trips at the right DEPTH everywhere without a per-config number. Same approach
// as clang's Sema::runWithSufficientStackSpace.
//
// Returns SIZE_MAX where the platform cannot report its stack bounds, which
// makes every caller's guard a no-op rather than a false positive.
size_t   phorm_stack_headroom(void);

// ============================================================================
// Memory Operations (wrappers around stdlib)
// ============================================================================

void*    phorm_alloc(size_t bytes);                            // malloc + memset(0)
void*    phorm_malloc(size_t bytes);                           // raw malloc
void     phorm_free(void* ptr);                                // free (null-safe)
void*    phorm_realloc(void* ptr, size_t newSize);             // realloc

// Aligned allocation pair, tracked by PHORM_TRACK_ALLOCS just like the
// regular phorm_malloc / phorm_free. Use for large page-aligned buffers
// (JIT fiber stacks) where plain malloc's alignment is insufficient.
// `alignment` must be a power of two; on POSIX it's rounded up to at
// least sizeof(void*). phorm_free_aligned must be paired with
// phorm_malloc_aligned — mixing with phorm_free is UB on Windows where
// the CRT uses a different allocator header for aligned blocks.
void*    phorm_malloc_aligned(size_t bytes, size_t alignment);
void     phorm_free_aligned(void* ptr);

// Register a pre-existing pointer with the allocation tracker. Used by
// subsystems that need a non-malloc allocator (mmap for page-aligned
// guarded buffers, VirtualAlloc, etc.) but still want their allocations
// to show up in phorm_dump_allocs. No-op when PHORM_TRACK_ALLOCS isn't
// defined. The caller is responsible for a matching phorm_track_external_free
// at release time.
void     phorm_track_external_alloc(void* ptr, size_t bytes);
void     phorm_track_external_free(void* ptr);

// ============================================================================
// Comptime freeze arena (comptime value materialization)
// ============================================================================
//
// Brackets the bounded value-capture copy-ctor run during `#run`
// evaluation. Between phorm_freeze_begin() and phorm_freeze_end() on
// the calling thread, the whole allocation family
// (phorm_alloc/malloc/realloc/free, aligned pair) is redirected into a
// compiler-owned bump arena instead of the real (PhormAllocator) heap:
//   alloc/malloc      -> bump a chunk, return the live in-process
//                         address (so the copy ctor's pointer writes
//                         work during the build), record (allocId,size)
//   realloc           -> bump-new + copy old->new (old = dead slack)
//   free              -> no-op (the arena is freed/handed off as a unit)
// The redirect is per-thread (a thread_local arena pointer; null =
// inactive) so concurrent actor / parallel-worker allocations on other
// threads are unaffected. Arena chunks never move for the run's
// duration, so returned pointers stay valid until phorm_freeze_end().
// Nesting is not supported (one bounded capture at a time); begin()
// while already active is a hard error.
void     phorm_freeze_begin();
void     phorm_freeze_end();
int      phorm_freeze_active();   // 1 if a freeze arena is active on this thread
size_t   phorm_freeze_reloc_count();  // # class-1 relocs recorded so far

// Provenance barrier: called from the interpreter store path
// (MOV_MR, sz==8) and the memcpy/memmove intrinsics. No-ops unless a
// freeze arena is active on the calling thread. note_store records a
// class-1 reloc when a typed pointer-width store is arena→arena;
// note_copy propagates recorded relocs across an arena→arena bulk copy
// (a non-arena source is leaf data, frozen verbatim — no taint).
void     phorm_freeze_note_store(void* dst, void* val);
void     phorm_freeze_note_copy(void* dst, const void* src, size_t n);

// Tell the barrier the parent-IR rodata range (call after
// phorm_freeze_begin) so a stored pointer into rodata is class-2 (2B).
void     phorm_freeze_set_rodata(const void* base, size_t size);

// 3B: non-null diagnostic iff the freeze run saw a non-owned/borrowed/
// code pointer store (value not RAII-sound / not freezable). The
// returned string outlives phorm_freeze_end; query before it.
const char* phorm_freeze_error();

// Serialize the arena into one linear image + a resolved
// relocation table (call after the capture run, before
// phorm_freeze_end). Image/table valid until phorm_freeze_end.
//   reloc_entry: returns kind (1=image-internal target, 2=parent
//   rodata target) and fills the image slot offset + target offset
//   (image offset for class-1, rodata offset for class-2); -1 if OOB.
void        phorm_freeze_finalize();
size_t      phorm_freeze_image_size();
const void* phorm_freeze_image_data();
size_t      phorm_freeze_root_offset();
size_t      phorm_freeze_reloc_table_count();
int         phorm_freeze_reloc_entry(size_t i, size_t* slotOff, size_t* targetOff);

void*    phorm_memcpy(void* dst, const void* src, size_t n);   // memcpy, returns dst
void*    phorm_memset(void* dst, int val, size_t n);           // memset, returns dst
void     phorm_memmove(void* dst, const void* src, size_t n);  // memmove
// The charging forms: actor code's copies (the pipeline's chargeRuntimeCopies retargets them), which charge
// the running actor for `n` bytes before copying. Plain code's never look for an actor.
void*    phorm_memcpy_charging(void* dst, const void* src, size_t n);
void*    phorm_memset_charging(void* dst, int val, size_t n);
void     phorm_memmove_charging(void* dst, const void* src, size_t n);
int      phorm_memcmp(const void* a, const void* b, size_t n); // memcmp

// Allocation leak tracker dump. No-op unless built with PHORM_TRACK_ALLOCS.
void     phorm_dump_allocs();

// Range-lookup a (possibly mid-page) code pointer against the alloc tracker.
// Returns 0=untracked, 1=live, 2=freed(stale). On a stale hit it prints the
// containing page plus the resolved alloc + free call-sites -- a diagnostic aid for
// executing-freed-JIT-code bugs. No-op returning 0 unless built with PHORM_TRACK_ALLOCS.
int      phorm_dbg_query_code_ptr(void* ptr);

// Live allocation counters. When PHORM_TRACK_ALLOCS is compiled in,
// these return the current number of outstanding allocations and the
// total bytes they cover — an allocation is "live" between its
// phorm_alloc / phorm_malloc / phorm_realloc success and the matching
// phorm_free. Used by the C++ test suite to take before/after
// snapshots around a Phorm run and assert a zero net delta.
// When PHORM_TRACK_ALLOCS is *not* compiled in, both return 0.
int64_t  phorm_live_alloc_count();
int64_t  phorm_live_alloc_bytes();
// This process's working set, peak working set and PRIVATE (committed) bytes,
// in KB. Private is the one that answers "whose memory is it": working set also
// counts mapped DLL and driver pages. Zero where the platform has no answer.
void     phorm_process_memory(size_t* rssKB, size_t* peakRssKB, size_t* privateKB);
// The most private (committed) memory this process has held at once, in KB. Linux has
// no peak commit, so there it is peak RSS (VmHWM). Zero where the platform has no answer.
size_t   phorm_process_peak_private_kb();
// Print this process's `topN` largest committed PRIVATE allocations (grouped by
// allocation base) with how much of each is resident, plus per-heap busy vs
// committed bytes, to stderr. Answers "which block is the private commit" where
// the totals above cannot. Windows only; prints nothing elsewhere.
void     phorm_dump_private_regions(int topN);
// Cumulative (monotonic) count of every allocation since process start, freed
// or not -- a before/after delta gives true allocations-per-iteration. Returns
// 0 when PHORM_TRACK_ALLOCS is not compiled in. Exposed to Phorm as the
// alloc_total_count() intrinsic (alloc_live_count() reads the net counter above).
int64_t  phorm_alloc_cumulative_count();
// High-water mark of live bytes, and cumulative allocated bytes. Exposed to
// Phorm as alloc_peak_bytes() / alloc_total_bytes(); alloc_live_bytes() reads
// the net byte counter above. Peak is the one that cannot be reconstructed after
// the fact, and the one an over-allocation question (growth factors, transient
// doubling during a realloc) actually asks.
int64_t  phorm_alloc_peak_bytes();
int64_t  phorm_alloc_cumulative_bytes();

// Compile-origin leak filter master switch. 0 = compiled out (zero overhead), 1 =
// active. Flip THIS ONE constant to re-enable every gated block (this header,
// runtime_helpers.cpp, work_stealing_pool.h) at once, then re-point the leak-check
// consumers (test_main LeakListener, requireRunsCleanNoLeak, test_memory_leaks) at
// the phorm_live_runtime_alloc_* getters. See the block below for the full rationale.
#define PHORM_LEAK_COMPILE_FILTER 0

// Compile-origin leak filter -- DISABLED (kept behind PHORM_LEAK_COMPILE_FILTER for a
// future where comptime runs on compile-pool workers). phorm_live_runtime_alloc_* are the live
// totals EXCLUDING allocations made inside a compile-pool job (tagged via
// PhormCompileJobScope); a per-test leak check could read them to ignore a worker's
// transient comptime allocation that the single process-global tracker would
// otherwise misattribute. Compiled out for zero overhead. Re-enable by setting PHORM_LEAK_COMPILE_FILTER to 1
// above (+ re-point the leak-check consumers); see runtime_helpers.cpp for the full recipe.
#if PHORM_LEAK_COMPILE_FILTER  // leak-filter (disabled)
int64_t  phorm_live_runtime_alloc_count();
int64_t  phorm_live_runtime_alloc_bytes();

// RAII marker: while any instance is alive on the calling thread, allocations made
// on that thread are tagged compile-origin and excluded from the runtime live totals
// above. The compile pool wraps each job's execution in one -- covering its workers
// and the calling thread when it participates via helpUntil. Nests via a counter.
struct PhormCompileJobScope {
    PhormCompileJobScope();
    ~PhormCompileJobScope();
    PhormCompileJobScope(const PhormCompileJobScope&) = delete;
    PhormCompileJobScope& operator=(const PhormCompileJobScope&) = delete;
};
#endif  // leak-filter

// Runtime query: returns 1 when the tracker is actually compiled in
// (i.e. phorm_alloc / phorm_free record allocation lifecycle events
// and the _live_alloc_ getters return meaningful values), 0 when
// it isn't. Use this from test code compiled against runtime_helpers.h
// to short-circuit leak assertions on builds that don't have the
// tracker — without needing PHORM_TRACK_ALLOCS set in the caller's
// own preprocessor config. The flag is defined in the same
// translation unit as the allocator wrappers, so its value reflects
// the actual runtime behavior of the linked platphorm library.
int      phorm_alloc_tracker_enabled();

// Mark that the CURRENT scope deliberately induces an allocator diagnostic
// (a double-free / free-of-unallocated) as the thing under test -- e.g. the
// fiber_lock_audit tests that free(p) twice to trip trackFree's diagnostic
// throw and prove the fiber_seh Mechanism B path leaves no stranded lock.
// When the depth is > 0, trackFree tags its stderr line "[TRACK_ALLOCS_EXPECTED]"
// instead of "[TRACK_ALLOCS]" so the gate's alert scan (which greps the latter)
// does not count a deliberate, test-owned diagnostic as a regression -- while the
// diagnostic THROW (the behavior under test) is entirely unchanged, and the line
// still prints (tagged) for log visibility. A nesting COUNTER, not a bool, so
// overlapping scopes compose. `on != 0` pushes, `on == 0` pops. Defined
// unconditionally (links in tracker-off builds too). Prefer the RAII wrapper in
// test code.
void     phorm_expect_alloc_alert(int on);

// Set the "current Phorm source location" hint for the next allocation on
// the current thread. The interpreter calls this with &instr before every
// intrinsic_alloc / intrinsic_malloc / intrinsic_realloc so the tracker can
// group leaked allocations by IR Instruction* instead of the (collapsed)
// C++ return address inside intrinsic_alloc. Pass nullptr to clear. JIT
// code never calls this; the JIT path falls back to _ReturnAddress() and
// gets per-call-site grouping for free.
void     phorm_set_alloc_source_hint(void* hint);
void*    phorm_get_alloc_source_hint();

// Implementation detail: takes a pre-captured return address and
// returns either the thread-local hint (if set) or the supplied
// fallback. Out-of-line so only the hint check lives in a single
// place; the return address capture must happen at each macro call
// site so the platform intrinsic evaluates in the caller's frame.
void*    _phorm_call_site_impl(void* fallback);

// Effective allocation source site: the caller-set thread-local hint
// if present, otherwise the caller's return address. A macro (not an
// inline function) so the return-address intrinsic always evaluates
// in the calling function's frame — `inline` in the header offers no
// guarantee of actual inlining, and an out-of-line helper would
// capture its own frame's return address instead of the caller's.
// Use this to "establish a site for downstream calls":
//
//     void* saved = phorm_get_alloc_source_hint();
//     phorm_set_alloc_source_hint(getCallSite());
//     // ... call into phorm_alloc / phorm_free ...
//     phorm_set_alloc_source_hint(saved);
//
// callerReturnAddress() is the bare return address, an intrinsic with no call: an entry point
// whose site is needed only sometimes (the heap's, when tracking is off) captures it and
// resolves it with _phorm_call_site_impl only where the site is used, still within the call
// that set the hint.
#ifdef _MSC_VER
#include <intrin.h>
#define callerReturnAddress() _ReturnAddress()
#else
#define callerReturnAddress() __builtin_return_address(0)
#endif
#define getCallSite() _phorm_call_site_impl(callerReturnAddress())

// Callback type for JIT-address-to-symbol lookup. Returns the name of the
// JIT-compiled function whose code range contains addr, and writes the
// offset within that function to *outOffset. Returns nullptr if the address
// doesn't fall in any registered function. transphorm registers the hook from
// JitCompiler::compileAll once the dispatch table is built so phorm_dump_allocs
// can print Phorm function names alongside the raw JIT addresses.
typedef const char* (*PhormJitFuncLookupFn)(void* addr, long long* outOffset);
void     phorm_set_jit_func_lookup(PhormJitFuncLookupFn fn);
// The registered lookup (or nullptr). Lets the crash/hang diagnostics name JIT
// code-cache frames without a hard link dep on jit_compiler's internal.
PhormJitFuncLookupFn phorm_get_jit_func_lookup();

// Crash/hang diagnostics ----------------------------------------------------
// A transphorm-registered callback that dumps the CURRENT interpreter state
// (executing Phorm function, IR instruction index + rendered instr, register
// file) for the faulting/hung thread. Registered from the interpreter; invoked
// by the SEH crash handler (fiber_seh) and the hang watchdog after the native
// stack, so a crash/hang report says WHAT Phorm code was running, not just where
// in native code. No-op until registered.
// `exceptionPointers` is the crash's EXCEPTION_POINTERS* (as void* to keep this
// header Win32-clean), or nullptr for a hang. The dumper uses it for the minidump
// + register context; the interp-state dump reads the thread's current context.
typedef void (*PhormCrashContextFn)(void* exceptionPointers);
void     phorm_set_crash_context_dumper(PhormCrashContextFn fn);
void     phorm_run_crash_context_dumper(void* exceptionPointers);

// THE SHUTDOWN A PANIC OWES, run by `phorm_panic` itself instead of by unwinding.
//
// A panic raised from JIT-compiled Phorm may reach no handler at all: JIT frames carry
// no EH `.pdata`, so the dispatcher cannot walk out of one -- neither a C++ `catch` nor
// an SEH `__except` at the host boundary sees the throw, and `std::terminate` is not
// reached either; the process dies on the raw `0xE06D7363`. All three were measured.
// `fiber_seh`'s vectored handler already works around the same cause for actors and
// coroutines ("Mechanism B") and says so; it simply does not cover the main stack.
//
// So the runtime's `FatalShutdown` RAII guard -- whose purpose is that a panic still
// runs `#on_exit` and `runFini` -- would fire interpreted and never under the JIT. This hook
// lets platphorm run that same sequence without knowing
// what an Interpreter is, before the throw rather than during an unwind that may not
// happen. It MUST be idempotent: on the paths where the throw IS caught, the guard runs
// the sequence again.
typedef void (*PhormFatalShutdownFn)(void);
void     phorm_set_fatal_shutdown_hook(PhormFatalShutdownFn fn);
// Runs the registered hook, if any (runtime_hooks.cpp; phorm_panic is its caller).
void     phorm_run_fatal_shutdown_hook();

// Callback type for IR-Instruction-to-symbol lookup. The interpreter sets
// allocation source hints to &instr (an IR Instruction*); phorm_dump_allocs
// uses this hook to format such hints as a Phorm function name. Returns
// nullptr if the pointer doesn't fall inside any known function's block
// instruction storage. transphorm registers the hook once the IR is built.
typedef const char* (*PhormIrInstrLookupFn)(void* instr);
void     phorm_set_ir_instr_lookup(PhormIrInstrLookupFn fn);
// The registered lookup (or nullptr), for the allocation tracker's reports.
PhormIrInstrLookupFn phorm_get_ir_instr_lookup();

// ============================================================================
// Timer Operations (platform-specific high-resolution timer)
// ============================================================================

int64_t  phorm_timer_start();                    // Returns current timer value
double   phorm_timer_elapsed_us(int64_t start);  // Microseconds since start
double   phorm_timer_elapsed_ms(int64_t start);  // Milliseconds since start
double   phorm_timer_elapsed_s(int64_t start);   // Seconds since start
void     phorm_sleep_ms(int64_t ms);             // Sleep for N milliseconds
void     phorm_sleep_us(int64_t us);             // Sleep for N microseconds (~100 us precision)

// Applies the Phorm heap's flags (alloc-jitter) at process start, before any allocation.
void     phorm_heap_init(void);
// The allocator serving the Phorm heap in this build: PhormAllocator, or the CRT under ASan.
const char* phorm_heap_name(void);

// Program args (argv) for os::args(). phorm_set_program_args is called once by
// the runtime before init/main; __argc/__argv intrinsics read the stored copy.
void     phorm_set_program_args(int argc, const char* const* argv);
int64_t  phorm_argc();                           // argv element count
char*    phorm_argv(int64_t i);                  // argv[i], or null out of range

// User-side profile module hooks (scripts/modules/profile.phorm). Read/write
// the void* scratch slot on g_currentActorState->profileProducer.
// nullptr when called outside an actor context. Defined in
// runtime_helpers.cpp.
void*    phorm_actor_profile_get();
void     phorm_actor_profile_set(void* p);

// ============================================================================
// Hash Operations (pure algorithm, no state)
// ============================================================================

// ============================================================================
// RAII Lifecycle (destructors and copy constructors for handle types)
// ============================================================================

// A closure is these five 64-bit words, in this order, stored at [0]..[4]:
//
//     { func_ptr, env_ptr, env_size, env_drop_fn, env_copy_fn }
//
// Create, copy and destroy below all agree about this layout, and IRGen emits loads
// against the same slots.
//
// Guarded because the declarations below sit OUTSIDE this header's `#ifdef __cplusplus`.
#ifdef __cplusplus
constexpr size_t CLOSURE_WORDS = 5;
constexpr size_t CLOSURE_SIZE  = CLOSURE_WORDS * sizeof(int64_t);
#endif

// Closure create: allocates a CLOSURE_SIZE struct.
// env_drop_fn
// / env_copy_fn are funcIds into the JIT dispatch table (or the
// interpreter callable registry) for the per-literal-generated env
// helpers. Both are 0 when the env has only primitive captures.
int64_t  phorm_closure_create(int64_t funcAddr, int64_t envPtr, int64_t envSize,
                              int64_t envDropFn, int64_t envCopyFn);

// Single shared JIT dispatch table: funcId → native code pointer.
// Installed once by JitCompiler::compileAll after it resolves every
// funcId to JIT-emitted code, and read by every subsystem that needs
// to dispatch a funcId in a running process: coroutines, actors,
// threads, signal handlers, closure env helpers. Null under pure
// interpreter runs — subsystems fall through to the RuntimeCallbacks
// interpreter path in that case.
void     phorm_set_jit_dispatch_table(void** table, uint32_t count);
void**   phorm_get_jit_dispatch_table();

// Bounds-checked read of one entry. Returns null for "no table" and for a funcId
// past the end -- a raw `phorm_get_jit_dispatch_table()[funcId]` is undefined
// behaviour for the latter. Prefer this
// at every funcId dispatch; the raw base is for code that bakes slot addresses.
void*    phorm_jit_dispatch_entry(uint32_t funcId);

// Tear down an executable's environment: run its env-drop helper (a funcId of an
// IRGen-generated `void(byte* env)` that destroys each owning slot), then free the
// buffer. Shared by closure destroy and coroutine destroy so the two cannot drift.
// envDropFn 0 = no owning slot; envPtr 0 = no env. `who` names the caller in the
// diagnostic for a helper with no dispatch entry.
void     phorm_run_env_drop(int64_t envPtr, int64_t envDropFn, const char* who);
// Call a drop funcId (`void(T*)` or an env-drop helper `void(byte*)`, the same ABI) on
// `addr` through the dispatch table. No entry for a nonzero funcId is a broken invariant
// and throws, naming `who`. dropFn 0 is a no-op.
void     phorm_run_drop_fn(void* addr, int64_t dropFn, const char* who);
// Drop a message nobody will receive (a coroutine's or an actor's): a boxed one is a heap cell
// holding the value (an env of one slot, so the env routine drops and frees it); an unboxed owner
// is the word itself, dropped in place. dropFn 0 drops nothing (a boxed cell is still freed).
void     phorm_drop_unreceived_message(int64_t value, int64_t dropFn, bool boxed, const char* who);

// Fill one existing dispatch-table slot with a late-bound foreign address.
// Does not itself grow the table
// -- call phorm_grow_jit_dispatch_table first for a funcId minted at runtime.
// False = no live table, or funcId out of range.
bool     phorm_bind_jit_dispatch_entry(uint32_t funcId, void* addr);

// Grow the dispatch table to cover `newCount` entries, for a funcId minted
// at RUNTIME -- one binding site that binds N distinct addresses, as a loop over
// a plugin directory does. Returns false when there is no live table, which is a
// normal interpreter-only outcome rather than an error.
//
// Safe only because the table's base is STABLE. Emitted code bakes that base for
// CALL_INDIRECT and, at every direct call, a base + funcId*8 slot address; a
// reallocating container would dangle all of them at once. See StableSlotArray.
typedef void (*JitDispatchGrowFn)(uint32_t newCount);
void     phorm_set_jit_dispatch_grower(JitDispatchGrowFn fn);
bool     phorm_grow_jit_dispatch_table(uint32_t newCount);

// The native entry point for a funcId -- JIT code, or the trampoline that
// bridges into the interpreter. Both are callable under the platform ABI, which
// is what makes this the address a C callback needs. Null if there is no live
// table or the id is out of range.
void*    phorm_get_jit_dispatch_entry(uint32_t funcId);

// Dispatch-slot contents for a foreign function pointer with no address --
// never bound, or bound to null (what a failed symbol lookup returns). Reports
// and aborts rather than letting the call reach address 0.
void     phorm_unbound_foreign_trap();

// TEMPORARY. Every runtime site that resolves a
// funcId picks between a native dispatch-table entry and an interpreter
// callback. Publishing a trampoline-only table in interpreter mode is supposed
// to flip those sites to the native branch -- but "the suite still passes" does
// NOT show that the branch changed, only that nothing broke. This reports which
// branch was taken, so the claim is measured. Set DISPATCH_TRACE=1 and count
// the lines.
#define DISPATCH_TRACE(site, isNative)                                        \
    do {                                                                      \
        static const bool _dt = std::getenv("DISPATCH_TRACE") != nullptr;     \
        if (_dt) std::fprintf(stderr, "[dispatch] %s %s\n", (site),           \
                              (isNative) ? "NATIVE" : "fallback");            \
    } while (0)

// Body funcId → frame-destructor funcId. JitFunctionTable populates
// the map after building the dispatch table; phorm_coro_destroy and
// the actor death-cleanup paths read it to invoke each body's
// __frame_dtor_<bodyName> when the handle is dropped while suspended.
// phorm_get_frame_dtor returns UINT32_MAX if the body has no
// frame destructor (i.e. drop-elab found no suspend points). The
// clear function is hooked into runtime shutdown / per-test reset.
void     phorm_set_frame_dtor(uint32_t bodyFuncId, uint32_t dtorFuncId);
uint32_t phorm_get_frame_dtor(uint32_t bodyFuncId);
void     phorm_clear_frame_dtor_map();

// Closure destructor: takes T* (pointer to slot holding closure pointer).
void     phorm_destroy_closure(int64_t selfAddr);

// Closure copy constructor: new-form ctor convention.
// `function closure(closure* src) -> closure` — takes a pointer to the
// source slot (8-byte closure handle), returns the new closure handle
// in RAX (MSVC small-type return ABI).
int64_t  phorm_copy_closure(int64_t srcAddr);

// Actor destructor: declared in actor_runtime.h (lives in actor_runtime.cpp)

// ============================================================================
// I/O and String Helpers (thin wrappers for JIT-callable intrinsics)
// ============================================================================

void     phorm_print(const char* str);              // print(char*) — prints + newline
void     phorm_print2(const char* str, const char* ending); // print(char*, char*)
void     phorm_eprint(const char* str);             // eprint(char*) — stderr + newline; safe for protocol streams
void     phorm_panic(const char* msg);              // panic(char*) — [PANIC] to stderr, then THROWS; never returns
void     phorm_set_autoflush(int enabled);          // set_autoflush(bool) — default true
void     phorm_enum_wrong_variant();                // __enum_wrong_variant — throws

// ============================================================================
// Environment Operations (closures, coroutines)
// ============================================================================

int64_t  phorm_env_alloc(int64_t size);                          // malloc + zero

// ============================================================================
// JIT Trace Helpers
// ============================================================================

// Called by JIT-compiled code when instruction tracing is enabled.
// Prints "  DROP" to stdout so trace-based test assertions can count JIT drops.
void     phorm_trace_drop();

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Allocation-source-hint RAII Guard
// ============================================================================
//
// Swap the thread-local allocation source hint for the lifetime of a
// scope, then restore it. Runtime helpers that internally call into
// phorm_alloc / phorm_free — phorm_destroy_closure, phorm_copy_closure,
// phorm_thread_spawn, phorm_actor_spawn, … — use this to make the
// inner calls attribute to their own caller rather than to their own
// function body. Typical usage at the top of the helper:
//
//     AllocSourceHintGuard hg(getCallSite());
//
// getCallSite() is a macro (above) that returns the existing hint if
// one is already set (an outer caller established a better site, e.g.
// an IR Instruction* from the interpreter) or the capture-site's
// _ReturnAddress() otherwise. On destruction the guard restores
// whatever the hint was before — null for the common top-level case.
struct AllocSourceHintGuard {
    void* saved;
    explicit AllocSourceHintGuard(void* newHint) : saved(phorm_get_alloc_source_hint()) {
        phorm_set_alloc_source_hint(newHint);
    }
    ~AllocSourceHintGuard() { phorm_set_alloc_source_hint(saved); }
    AllocSourceHintGuard(const AllocSourceHintGuard&) = delete;
    AllocSourceHintGuard& operator=(const AllocSourceHintGuard&) = delete;
};

// The runtime's helpers by address, so a leak report's call site inside one prints its name
// (resolveSiteName; an AOT image has no PDB to ask). Each runtime file registers ITS OWN helpers
// with a file-scope RuntimeSymbolList, so the registry names exactly the files a program links:
// one table naming every helper would link every subsystem into every image.
struct RuntimeSymbol {
    void*       addr;
    const char* name;
};
struct RuntimeSymbolList {
    RuntimeSymbolList(const RuntimeSymbol* symbols, size_t count);
};
// The registered runtime function `site` returns into, or nullptr when it is in none (or too
// far past the nearest one to be inside it): the allocation tracker names a leak site with it.
const RuntimeSymbol* lookupRuntimeSymbol(void* site);
#define PHORM_RUNTIME_SYMBOL(fn) RuntimeSymbol{reinterpret_cast<void*>(&fn), #fn}
#endif  // __cplusplus

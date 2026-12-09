#pragma once

#include <platphorm/actor_runtime.h>
#include <platphorm/executable_status.h>
#include <platphorm/io_backend.h>

#include <transphorm/execution_context.h>
#include <transphorm/execution_stats.h>
#include <transphorm/jit_compiler.h>

#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <optional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>

// Where one parameter arrives, for code that has to reproduce the ABI by hand
// rather than have codegen do it: the JIT->interpreter bridge (a native caller
// whose arguments are already in registers) and callFunctionOnContext (a
// synthetic call that has to place them). "Param i lives in PARAM_REG[i]" is
// wrong twice over -- it loses floating-point arguments to the wrong bank, and
// it is not the rule on SysV.
//
// Win64 assigns BY POSITION -- param i takes PARAM_REG[i] or XMM_PARAM_REG[i]
// according to its class, and only the first NUM_PARAM_REGS get a register.
// That is the rule `computePreferredColors` (ssa_pipeline.cpp) already applies
// to a callee's own parameters, and this follows it so the two cannot drift.
//
// SysV counts the integer and FP banks INDEPENDENTLY, so the position rule loses
// every argument after the first floating-point one (`ForeignFnPtr: inbound call
// forwards floats in the right bank` checks this on Linux).
//
// classifyParamSlot below implements neither rule itself -- it delegates to
// x64::abiClassifyArgs, which owns both, so there is one classifier rather than
// two hand-written conventions.
//
// NOT modelled: a hidden sret pointer, which occupies slot 0 and shifts every
// param down one. Callers here are integer/FP-returning callbacks and actor and
// coroutine entries, none of which return by hidden pointer; a callback that
// did would need this to grow that case rather than be assumed to work.
struct ParamSlot {
    bool   isFp = false;
    bool   inRegister = false;
    size_t regIndex = 0;    // index into PARAM_REG / XMM_PARAM_REG (if inRegister)
    size_t stackIndex = 0;  // index into the overflow area (if !inRegister)
};

// Delegates to x64::abiClassifyArgs -- THE ABI classifier -- rather than
// re-deriving the placement rule. `regIndex = i` is Win64's POSITIONAL rule
// ("arg i takes slot i in whichever bank its type selects"); under SysV's
// independent banks it reads `mixed(i64, double, i64, double, i64, i64)` as
// int0/fp1/int2/fp3/int4/int5 instead of int0/fp0/int1/fp1/int2/int3.
//
// A second copy of an ABI rule is how the two sides of one call stop agreeing;
// the classifier's own contract says every marshal site must route through it.
ParamSlot classifyParamSlot(
        const std::vector<std::pair<ISymbol, const TypeInfo*>>& params,
        size_t i, const TypeRegistry& types);

struct CallableInfo;  // callable_registry.h
// On-demand materialization of an imported
// function's body during comptime execution. IRGen::generate sets this around a
// compile so a DROP/CALL of an imported entity whose body wasn't eager-loaded
// (module compiles skip that) can pull it at the reference. Null outside a compile.
extern thread_local std::function<Function*(CallableInfo*)> g_materializeImportedFn;

//#define DEEPDEBUG
//#define DEBUG_INIT    // Uncomment to see global initialization debug output

// Platform-specific includes for file_exists
#ifdef _WIN32
#include <io.h>
#define F_OK 0
#define access _access
#else
#include <unistd.h>
#endif

//#define DEBUG_ACTORS  // Uncomment to see actor scheduling debug output
#ifdef DEBUG_ACTORS
#define ACTOR_DEBUG(fmt, ...) do { fprintf(stderr, "[ACTOR] " fmt "\n", ##__VA_ARGS__); fflush(stderr); } while(0)
#else
#define ACTOR_DEBUG(fmt, ...) ((void)0)
#endif

// Forward declaration
class Interpreter;

// Thread-local interpreter pointer for runtime operator dispatch
Interpreter* getCurrentInterpreter();

/**
 * Interpreter - x86-64 register-machine interpreter
 *
 * Executes the same post-pipeline IR the JIT emits bytes for: physical
 * GPR/XMM state in CPUState (gpr[16] with x86 size semantics, vec[16],
 * RFLAGS), a real contiguous stack (CallStack) addressed through RSP/RBP,
 * and x86-style call/return via return-point pointers pushed at [RSP].
 * Dispatch is the executeInstr switch for static ops plus the OpRegistry
 * runtime-handler table for registered ops (CALL, DROP, super-instructions).
 * JIT-compiled callees are entered through callJitCode; RAII cleanup is
 * explicit DROP instructions inserted by drop elaboration. Coroutine and
 * actor lifecycles live in the runtime (phorm_coro_* / actor_runtime.cpp),
 * not here.
 */
class Interpreter {
    friend class CallableRegistry;

public:
    // `image` receives the program's data segments now and its native code if it is JIT-compiled;
    // it must outlive this Interpreter and every lookup of that code.
    Interpreter(IR& program, ProgramImage& image);
    ~Interpreter();  // Destructor for debug tracing

    /// Execute the program (requires main function)
    void run(bool printInstructions);

    JitCompiler::CompileStats jitCompileAll(bool trace);
    // The code dump's handle on the compile a run does (captureCodeDump / renderCodeDump).
    JitCompiler& jitCompiler() { return jitCompiler_; }
    // Trampoline-only dispatch table for a JIT-off run.
    int jitBuildTrampolineTable();

    // The run needs nothing from the IR: every entry point is native (see ImageEntries).
    bool imageComplete() const { return image_->entries.complete; }

    /// Get the marshal stub for interpreter→JIT calls with mixed GPR/XMM args.
    void* getJitMarshalStub() const { return jitCompiler_.getMarshalStub(); }

    /// Free the body of every program function the JIT emitted native code for
    /// (Function::releaseBody). Under JIT nothing interprets them afterwards: main and
    /// everything it calls are native, and the lifecycle bodies run natively too
    /// (runLifecycleNative). All or nothing: if any function has no native code it may
    /// still interpret any other, so nothing is released. Returns the number released;
    /// `kept` receives the number without native code.
    size_t releaseNativeCompiledBodies(size_t* kept);
    // Record main and every lifecycle body's native entry, in run order, into the image
    // (ImageEntries), so a run whose IR is released reads the image.
    void captureImageEntries();

    /// Run a no-argument lifecycle body (init / thaw / entry / exit / fini) as native
    /// code if the JIT compiled it. True when it ran. A body whose IR was released
    /// and has no native code is a broken invariant, and throws.
    bool runLifecycleNative(Function* fn);

    /// Run only __phorm_init (for module global initialization, no main required)
    void runInit();

    /// Run a no-argument startup body (thaw / entry), native when compiled, else interpreted.
    void runStartupBody(Function* fn);

    /// Run every imported module's __phorm_thaw (dep order): their #run-frozen globals,
    /// final by the time anything imports them. A comptime #run needs them as much as
    /// main does; only the module under compile's own thaw is real-run-only.
    void runDepThaws();

    /// Run __phorm_fini (destroys needsCleanup globals in reverse order).
    /// Invoked automatically after main() returns.
    void runFini();

    /// The end of a run, shared by the normal path and the FATAL path (a panic
    /// escaping main), so an atexit hook still runs when it matters most: stop
    /// the actors and threads, run the `#on_exit` hooks, then runFini -- skipped
    /// when a fatal stop left something running. `fatal` guards each callee
    /// individually and bounds the stop. See the definition.
    void finishRun(bool fatal);
    /// The `#on_exit` hooks, once.
    void runExitHooks(bool fatal);

    /// finishRun(fatal), once per instance: the guard around main and the panic
    /// hook both reach it.
    void stopAfterPanic();

    /// Get initialized global memory (after runInit, for module loading)
    const std::vector<char>& getGlobalMemory() const { return globalMemory; }
    const std::vector<char>& getRodataMemory() const { return rodataMemory; }

    // Mutable accessors. Used by op_registry's handlers (GLOBAL_ADDR /
    // RODATA_ADDR) to compute the address of an element. Production code that
    // shouldn't mutate the buffers still uses the const overloads above.
    std::vector<char>& getGlobalMemoryMutable() { return globalMemory; }
    std::vector<char>& getRodataMemoryMutable() { return rodataMemory; }

    /// Get return value from main function
    int64_t getReturnValue() const {
        return mainCtx_.returnValue;
    }

    // Set command-line arguments for main(int argc, char** argv)
    void setProgramArgs(const std::vector<std::string>& args) { programArgs_ = args; }

    // Access to program for function lookup (used by runtime dispatch)
    IR& getProgram() { return program; }
    // Base for this program's OWN global block in the assembled buffer
    // (= total dep-block size / depSize when the buffer was built). The GLOBAL_ADDR resolver adds this
    // for an own-module (non-dep) reference; dep references use the accumulator's per-block base.
    size_t ownGlobalBase() const { return ownGlobalBase_; }

    // Call a function synchronously (for runtime operator dispatch)
    // Used by containers to call user-defined operators
    int64_t callFunctionSync(Function* func, std::vector<int64_t> args);
    int64_t callFunctionSync(ISymbol funcName, std::vector<int64_t> args);
    int64_t callFunctionOnContext(ExecutionContext& ctx, Function* func, std::vector<int64_t> args);
    // Nested run with the arguments ALREADY in their registers -- the raw
    // machine-call shape an `#asm` block's `CALL name` needs, and the core
    // callFunctionOnContext delegates to once it has marshalled its own.
    int64_t callFunctionRegisterArgs(ExecutionContext& ctx, Function* func);

    // DROP (and similar) may resolve type->destructor_ to a Function that
    // still lives in a store/eval Runtime -- not in this Interpreter's
    // program.functions. buildReturnPoints skips those bodies, so a nested
    // CALL inside them pushes a null returnPoint; the callee's RET then looks
    // like a top-level return and aborts callFunctionOnContext mid-glue
    // (leaking nested field dtors). Clone the body into this program,
    // re-resolve its CALLs, stamp return points into `ctx`, and return the
    // in-program body. No-op (returns `func`) when already in-program.
    Function* ensureProgramBody(Function* func, ExecutionContext& ctx);

    // Resolve `ci`'s dispatch body for THIS program/ctx: O(1) when the body
    // already carries program-lifetime return points, otherwise adopt-if-foreign + build via
    // ensureProgramBody. The adopted body is NOT cached back on ci->function: the ci
    // outlives a throwaway comptime-eval program, whose body would then dangle.
    // Used by the CALL and DROP interpreter paths.
    Function* adoptForDispatch(CallableInfo* ci, ExecutionContext& ctx);

    // Access main execution context (for JIT→interpreter bridge)
    ExecutionContext& getMainContext() { return mainCtx_; }

    // Access XMM0 return value (for compile-time evaluation of float/double #run blocks)
    int64_t getXmm0Bits() const { return mainCtx_.cpu.vec[0].i64[0]; }

    // Execute a single instruction (public for coroutine runtime)
    void executeInstr(ExecutionContext& ctx, Instruction& instr);
    // An instruction with an AVX-512 write mask, executeInstr's arm
    // for it: the lanes its k register selects, maskLaneBytes wide; a load or store touches
    // only those lanes' bytes, and the other lanes of a result are zeroed or keep the
    // pass-through (rs1, or rd for an op that reads rd).
    void executeMasked(ExecutionContext& ctx, Instruction& instr);

    // Jump to a target block (public for coroutine runtime)
    void jumpToBlock(ExecutionContext& ctx, BasicBlock* target);

    // Execute a function in a fresh context, returning the value in
    // RAX at exit (0 for void functions). Public for RuntimeCallbacks
    // trampolines (thread body, closure env drop/copy helpers) that
    // need to dispatch IR by funcId from C runtime code in interpreter
    // mode.
    int64_t executeFunction(Function* func, const std::vector<int64_t>& args);

    // Build return point table for all CALL instructions
    void buildReturnPoints(ExecutionContext& ctx);

    // Persistent-comptime-interpreter support. A comptime
    // interpreter reused across a module's grafts runs runInit ONCE; the program's
    // rodata segment grows as later grafts add literals. resyncRodata() copies the
    // new bytes into this interpreter's rodata buffer and, if that buffer relocated,
    // re-bakes every global slot that held a rodata pointer (so a baked pointer like
    // datetime's `char*<7> _WEEKDAY_SHORT` never dangles). collectRodataRelocSlots()
    // records those slots ONCE, right after runInit -- a flat 8-byte-aligned scan of
    // globalMemory for values inside the rodata range (zero false positives: a
    // statically-initialised global's value is a compile-time constant that can only
    // equal a runtime rodata address if it IS a baked rodata pointer).
    void collectRodataRelocSlots();
    void resyncRodata();

    // The GLOBAL segment grows across grafts too: a comptime macro taking a
    // 32-bit float parameter cannot materialise the argument as an immediate the
    // way a 64-bit double can, so it is placed in the global block and loaded
    // with LEA + MOVSS. Without a resync, every graft after the one that created
    // the persistent interpreter reads past the end of a buffer sized before
    // that global existed -- "GLOBAL_ADDR out of bounds: offset == globalMemory.size()".
    void resyncGlobals();
    // A static initializer written into an own global's slot AFTER this interpreter copied
    // the slot (resyncGlobals copies only growth): a `#run` of plain data, whose slot exists,
    // zeroed, while its own #run runs here. Writes `n` bytes at own offset `offset`.
    void syncOwnGlobal(size_t offset, const uint8_t* data, size_t n);

    // Shared return-to-caller transition for X86_RET and the fused
    // LEAVE_FRAME (op_registry handle_leave_frame): pops the return-point
    // pointer at [RSP], routes top-level (null rp) vs caller resume, and
    // applies the call site's caller-side stack cleanup (shadow space +
    // overflow args when the CALL carries FLAG_CALL_MANAGES_SHADOW; 0
    // otherwise). Cleanup is a property of the CALL SITE, not of the
    // callee's epilogue form, so both return ops apply it uniformly.
    static void doReturn(ExecutionContext& ctx);

private:
    //==========================================================================
    // Data Structures
    //==========================================================================

    // Stack layout is now managed by RSP/RBP directly (no StackFrame objects)


    //==========================================================================
    // State
    //==========================================================================

public:
    // Callback for ActorRuntime - runs actor until blocked or complete.
    // ActorState is defined in actor_runtime.h (process-global, not interpreter-owned).
    void runActorFromRuntime(RuntimeActor& runtimeActor, ActorState& state);

#ifdef _DEBUG
    //==========================================================================
    // Debug-only: Bounds Checking (public for testing)
    //==========================================================================

    void markEndPointer(int64_t ptr);
    void unmarkEndPointer(int64_t ptr);
    void checkNotEndPointer(int64_t ptr, const char* operation);

    void registerArrayBounds(int64_t arrayAddr, int64_t dataPtr, size_t size, size_t capacity, size_t elemSize);
    void updateArrayBounds(int64_t arrayAddr, int64_t newDataPtr, size_t newSize, size_t newCapacity);
    void checkArrayIndex(int64_t arrayAddr, int64_t index, const char* operation);
    void checkPointerInBounds(int64_t ptr, size_t accessSize, const char* operation);
#endif

private:

    IR& program;

    // Compiles into image_'s code and dispatch table.
    JitCompiler jitCompiler_;
    // The program's image, never null: it owns the code the JIT emits
    // and the data segments below. Owned by whoever owns the run.
    ProgramImage* image_;

    // Main thread's execution context
    ExecutionContext mainCtx_;

    // The image's data segments, under the names the interpreter has always used.
    // Global data segment (equivalent to .data/.bss section)
    std::vector<char>& globalMemory;
    int64_t& globalBaseAddress;
    size_t& ownGlobalBase_;   // own block base (= depSize at buffer build)

    // Read-only data segment (equivalent to .rodata section)
    std::vector<char>& rodataMemory;
    int64_t& rodataBaseAddress;

    // Global slots that hold a rodata pointer, recorded once by
    // collectRodataRelocSlots() and re-baked by resyncRodata() when the rodata buffer relocates.
    using RodataReloc = ImageData::RodataReloc;
    std::vector<RodataReloc>& rodataPtrRelocs_;

    // Command-line arguments for main(int argc, char** argv)
    std::vector<std::string> programArgs_;

    // runFini idempotency: __phorm_fini emits real DROP IR, so running it
    // twice double-frees. Each Interpreter is constructed fresh per use
    // (per run; per-eval for the comptime child), so
    // this default-initialized flag needs no reset — it guards a single
    // instance against a second runFini regardless of how it is reached
    // (e.g. run()'s tail teardown AND a later explicit/destructor call).
    bool finiRan_ = false;
    bool exitHooksRan_ = false;   // #on_exit hooks are once-only, fatal path included
    bool panicStopped_ = false;   // stopAfterPanic is once-only (hook and guard both reach it)
    bool keptMemory_ = false;


    // Coroutine state is runtime-owned (InterpCoroutineState via
    // phorm_coro_* in interpreter_runtime.cpp / platphorm), not
    // interpreter-owned.
    // Actor state is process-global (actor_runtime.cpp), not interpreter-owned.

    // I/O Backend is a process-wide singleton (IoBackend::instance())
    // Stored io_poll results for indexed access by _io_poll_tag/socket/bytes
    std::vector<IoCompletion> pollResults_;

    // Regex state moved to thread-local storage in runtime_regex.cpp

#ifdef _DEBUG
    // Debug-only: Track end() pointers and array bounds
    std::unordered_set<int64_t> endPointers;

    struct ArrayBounds {
        int64_t arrayAddr;  // Address of array struct
        int64_t dataPtr;    // Pointer to data
        size_t size;        // Current size
        size_t capacity;    // Allocated capacity
        size_t elemSize;    // Element size in bytes
    };
    std::unordered_map<int64_t, ArrayBounds> arrayBoundsTable;  // Maps array addr -> bounds
#endif

    // Execution position is now in ExecutionContext

    //==========================================================================
    // Return Point Table
    //==========================================================================

public:
    //==========================================================================
    // JIT Dispatch Helper
    //==========================================================================

    // Call JIT-compiled native code via marshal stub, storing result in ctx.
    // Handles GPR/XMM args, overflow args, shadow space cleanup, and FP returns.
    // Public so op_registry's handle_call / handle_call_indirect can
    // dispatch into JIT-compiled callees through this interpreter helper.
    void callJitCode(ExecutionContext& ctx, Instruction& instr, void* jitCode,
                     bool managesShadow);

    // Canonicalize a narrow-int CALL result (RAX + the callResult physreg) to
    // the width IRGen stamped on the CALL (instr.size + FLAG_SIGNED, see
    // IRGen::stampCallReturnCanon). The interpreter models a GPR as one
    // canonical int64 and compares at full width, but a C++ / extern / runtime
    // callee only guarantees the low `size` bytes per the x86-64 ABI -- the
    // upper bits are garbage (the io_poll_tag / _actor_select_read cases). This
    // boundary does the extension the JIT never needs (native code reads the
    // return narrowly), which is why there is no eager post-CALL MOVX in the IR.
    // Callers: callJitCode (extern / native / JIT-compiled Phorm) and the
    // INTRINSIC dispatch arm. No-op for size 0/8 and FP returns.
    static void canonicalizeCallResult(ExecutionContext& ctx,
                                       const Instruction& instr);

    // The single-register form of the above. Sign- or zero-extends `reg`'s
    // low `instr.size` bytes per FLAG_SIGNED; no-op for size 0/8. Exposed
    // for the actor I/O intercept (interpreter_actors.cpp), which is a call
    // boundary that writes RAX itself and has no callResult copy to fix up.
    static void canonicalizeNarrowValue(GPReg& reg, const Instruction& instr);

    // The same extension expressed as (width, signedness) rather than read off
    // an instruction's stamp. The instruction form above delegates here. Needed
    // by the HOST boundary (callFunctionRegisterArgs), which knows the callee's
    // declared return type but has no CALL instruction to read a stamp from.
    static void canonicalizeNarrowWidth(GPReg& reg, uint8_t size, bool isSigned);

private:

    //==========================================================================
    // Control Flow Helpers
    //==========================================================================

    // Enter a function (set pc to entry block)
    void enterFunction(ExecutionContext& ctx, Function* func);

    // jumpToBlock — declared in public section (used by coroutine runtime)

    //==========================================================================
    // Deep Copy and Destruction (RAII support)
    //==========================================================================


    // (destroy declared in public section for JIT bridge access)

    // Coroutine support: lifecycle is phorm_coro_* (interpreter_runtime.cpp
    // + platphorm) driving InterpCoroutineState — nothing lives here.
    // Actor support: lifecycle is in actor_runtime.cpp (extern "C" API).
    // Only runActorFromRuntime stays here (needs executeInstr).

    // executeInstr — declared in public section (used by coroutine runtime)

    //==========================================================================
    // Intrinsic Handlers
    //==========================================================================

    // I/O intrinsics
    void intrinsic_print(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_eprint(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_panic(ExecutionContext& ctx, Instruction& instr);

    // Internal intrinsics
    void intrinsic___enum_wrong_variant(ExecutionContext& ctx, Instruction& instr);

    // Memory intrinsics
    void intrinsic_memcpy(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_memset(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_memmove(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_memcmp(ExecutionContext& ctx, Instruction& instr);

    // Read the i'th OVERFLOW arg (i >= NUM_PARAM_REGS) from the
    // caller's stack slot. Intrinsic handlers reading args 4+ must use
    // this instead of `ctx.cpu.gpr[instr.callArgs[i]]` — cc_lowering
    // trims callArgs to NUM_PARAM_REGS entries and the value lives at
    // [rsp + SHADOW_SPACE + (i - NUM_PARAM_REGS) * 8] in the caller's
    // frame (where the pre-call MOV_MR put it). Args 0..3 are still
    // read the existing way ; cc_lowering rewrote those callArgs entries
    // to physreg indices, so `ctx.cpu.gpr[callArgs[i]]` is identical
    // to `ctx.cpu.gpr[PARAM_REG[i]]`. Treats the slot as int64_t —
    // pointer/size_t/etc. are extracted via cast at the call site.
    int64_t callArg(ExecutionContext& ctx, size_t i) const;

    // Read the i-th call argument the way the ABI passed it: from its classified
    // param register (callArgs[i]) when i < NUM_PARAM_REGS, else from the stack
    // overflow area (callArg). NUM_PARAM_REGS is 4 on Win64 but 6 on SysV, so an
    // arg that spills to the stack on Win64 (e.g. the 5th) is still a REGISTER
    // arg on SysV -- hardcoding "the 5th arg is on the stack" (callArg alone)
    // reads below RSP and crashes on Linux. Use this for any intrinsic arg at
    // index >= 4.
    int64_t callArgValue(ExecutionContext& ctx, Instruction& instr, size_t i) const;

    // SIMD intrinsics -- see runtime_simd.h.
    void intrinsic_simd_xor_repeating_key(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_memmem(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_classify(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_classify_until(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_parse_int_dec(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_caseinsensitive_eq(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_validate_utf8(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_validate_utf8_chunk(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_base64_encode(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_base64_decode(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_count_byte(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_compress_bitmap(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_simd_bsf(ExecutionContext& ctx, Instruction& instr);
    // An intrinsic IRGen always lowers inline (bit reinterprets, the IEEE math ops): reaching it throws.
    void intrinsic_lowered_inline(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_memchr(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_alloc(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_malloc(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_realloc(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_free(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_dump_allocs(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_alloc_total_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_alloc_live_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_alloc_live_bytes(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_alloc_peak_bytes(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_alloc_total_bytes(ExecutionContext& ctx, Instruction& instr);


    // Buffer intrinsics (len, empty, begin, end, back, find, contains) are all
    // inlined by IRGen — no interpreter handlers needed.

    // Timer intrinsics
    void intrinsic_timer_start(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_timer_elapsed_us(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_timer_elapsed_ms(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_timer_elapsed_s(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_sleep_ms(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_sleep_ms(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_argc(ExecutionContext& ctx, Instruction& instr);   // os::args()
    void intrinsic_argv(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_on_signal(ExecutionContext& ctx, Instruction& instr);
    // Per-actor scratch slot for the user-side profile module
    // (scripts/modules/profile.phorm). get/set on the void* stored in
    // g_currentActorState->profileProducer; nullptr when no
    // current actor. See platphorm/actor_runtime.h's ActorState.
    void intrinsic_actor_profile_get(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_profile_set(ExecutionContext& ctx, Instruction& instr);

    // File I/O intrinsics (primitive types — the io module wraps with File/FileRW enums)
    void intrinsic_file_open(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_file_read(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_stdin_read(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_set_stdio_binary(ExecutionContext& ctx, Instruction& instr);

    // LSP / compiler-as-library intrinsics
    void intrinsic_compile_json(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_resolve_module(ExecutionContext& ctx, Instruction& instr);

    // Binary-blob compile family. `_compile` runs the pipeline and populates
    // thread-local state; the accessor handlers read that state.
    void intrinsic_compile(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_with_lsp(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_at(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_ast_data(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_ast_size(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_severity(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_start_line(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_start_col(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_end_line(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_end_col(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_diag_message(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_kind(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_start_line(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_start_col(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_end_line(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_end_col(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_token_text(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_keyword_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_keyword(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_contextual_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_contextual(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_type_name_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_type_name(ExecutionContext& ctx, Instruction& instr);

    // Codegen-quality dump intrinsics (bench tool substrate).
    void intrinsic_compile_verify(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_print_timings(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_reset_timings(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_session_open(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_compile_session_close(ExecutionContext& ctx, Instruction& instr);

    void intrinsic_file_write(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_file_close(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_file_exists(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_file_size(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_file_errno(ExecutionContext& ctx, Instruction& instr);

    // Network I/O intrinsics (primitive types — the io module wraps with Socket/SocketRW enums)
    void intrinsic_listen(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_connect(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_accept(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_read(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_read_tmo(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_park_prepare(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_park_wait(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_park_release(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_park_cancel(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_cancel_socket(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_select_read(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_write(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_close_socket(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_shutdown_socket(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_setsockopt(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_set_autoflush(ExecutionContext& ctx, Instruction& instr);

    // Async Network I/O intrinsics (primitive types)
    void intrinsic_io_accept_async(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_read_async(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_write_async(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_poll_start(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_poll_tag(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_poll_socket(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_io_poll_bytes(ExecutionContext& ctx, Instruction& instr);

    // Error translation intrinsics
    void intrinsic_strerror(ExecutionContext& ctx, Instruction& instr);     // C errno
    void intrinsic_io_strerror(ExecutionContext& ctx, Instruction& instr);  // platform socket errors

    //==========================================================================
    // Closure Intrinsics
    //==========================================================================

    void intrinsic_env_alloc(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_env_free(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_closure_create(ExecutionContext& ctx, Instruction& instr);

    //==========================================================================
    // Coroutine Intrinsics
    //==========================================================================

    void intrinsic_coro_create(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_coro_resume(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_coro_yield(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_coro_status(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_coro_send(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_coro_recv(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_coro_set_suspend(ExecutionContext& ctx, Instruction& instr);

    //==========================================================================
    // Actor Intrinsics
    //==========================================================================

    void intrinsic_actor_spawn(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_send(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_receive(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_receive_tmo(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_self(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_alive(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_kill(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_wait(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_exit_reason(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_preemption_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_monitor_install(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_demonitor(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_destroy_closure(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_check_preempt(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_lowered_only(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_actor_set_suspend(ExecutionContext& ctx, Instruction& instr);

    //==========================================================================
    // Thread Intrinsics
    //==========================================================================

    void intrinsic_thread_spawn(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_thread_join(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_thread_count(ExecutionContext& ctx, Instruction& instr);

    // Macro kernel: comptime syntax-arena intrinsics. Each grabs g_comptimeSyntaxArena
    // (set by TypeChecker around comptime evaluation) and operates on it.
    // __syn_*_lit family lifts a primitive value to a literal AST node
    // registered in the arena, returning a Syntax handle (int64 in RAX).
    // __syn_instantiate clones a template by handle, fills its numbered
    // holes with the supplied Syntax values, registers the result, and
    // returns the new handle.
    void intrinsic_syn_int_lit(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_syn_str_lit(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_syn_float_lit(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_syn_bool_lit(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_syn_instantiate(ExecutionContext& ctx, Instruction& instr);
    // Register a list payload (vector of Syntax handles) for `$@xs`.
    void intrinsic_syn_list_lit(ExecutionContext& ctx, Instruction& instr);
    // `#@xs` stmt-list mode — lift each `char*` to a STRING_LITERAL Node
    // and bundle as a list. SPLICE_LIST_EXPR.mode tells the apply-time
    // walker to parse_stmt each element.
    void intrinsic_syn_str_list_lit(ExecutionContext& ctx, Instruction& instr);
    // Fresh-identifier minting + raw-text-to-syntax parsing.
    void intrinsic_gensym(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_parse_expr(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_parse_stmt(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_parse_type(ExecutionContext& ctx, Instruction& instr);
    // Handler-side comptime diagnostic emit (returns sentinel Syntax).
    void intrinsic_compile_error(ExecutionContext& ctx, Instruction& instr);
    // Decorator expansion substrate; returns the arena handle of
    // the currently-decorated decl (set by TypeChecker around its evaluation).
    void intrinsic_decoratee(ExecutionContext& ctx, Instruction& instr);
    // Type-aware macro substrate: returns a TYPE_REF Syntax handle
    // wrapping the type the surrounding context expects (assignment
    // target, function parameter, etc.). Returns -1 if no context type
    // is available at the splice site. TypeChecker sets
    // g_comptimeExpectedType around the comptime eval that invokes
    // this; outside that context the intrinsic returns -1.
    void intrinsic_expected_type(ExecutionContext& ctx, Instruction& instr);
    // `is_valid(Syntax) -> bool` — true iff the handle is a non-negative
    // arena index. The -1 sentinel is the codebase-wide convention for a
    // failed/missing Syntax (compile_error returns it; expected_type
    // returns it when no context type is available). Handlers use this
    // to gate before consuming a Syntax via _type_*/_decl_* intrinsics
    // (which themselves emit a diagnostic on a negative handle).
    void intrinsic_syntax_is_valid(ExecutionContext& ctx, Instruction& instr);
    // Type reflection intrinsics (operate on Syntax handles
    // wrapping TYPE_REF nodes; report comptime diagnostics on misuse).
    void intrinsic_type_kind(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_type_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_type_field_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_type_field_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_type_field_type(ExecutionContext& ctx, Instruction& instr);
    // `_type_has_trait(Syntax, char*) -> bool` — Syntax-based trait check.
    // Mirrors `hasTrait<T>("NAME")` (comptime intrinsic on a type param)
    // but takes a TYPE_REF Syntax handle, so macro handlers introspecting
    // a runtime-resolved type (e.g. expected_type()) can check trait
    // flags. Returns false on negative handle or non-TYPE_REF.
    void intrinsic_type_has_trait(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_module_has_sig(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_module_has_sig_text(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_module_dir_path(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_module_alias_module(ExecutionContext& ctx, Instruction& instr);

    // Decl-shape reflection on Syntax handles (operate on
    // un-type-checked AST nodes: FUNCTION_DECL / STRUCT_DECL / ENUM_DECL).
    void intrinsic_decl_kind(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_rename(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_param_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_param_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_param_type(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_return_type(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_body(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_body_stmt_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_body_stmt(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_field_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_field_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_field_type(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_variant_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_variant_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_variant_has_payload(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_variant_payload_type(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_tag_type(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_type_param_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_type_param_name(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_value_param_count(ExecutionContext& ctx, Instruction& instr);
    void intrinsic_decl_value_param_name(ExecutionContext& ctx, Instruction& instr);

    //==========================================================================
    // Memory Management
    //==========================================================================

};

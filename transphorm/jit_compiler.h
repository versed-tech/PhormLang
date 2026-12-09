#pragma once

// ============================================================================
// JIT Compiler Infrastructure
// ============================================================================
//
// Provides JitCompiler, which JIT-compiles eligible IR functions into a ProgramImage's code
// (CodeCache + JitFunctionTable, declared in code_image.h).

#include <platphorm/jit_unwind.h>         // JitFrameDesc: FunctionFrame
#include <platphorm/marshal_ctx.h>   // the interpreter->JIT call block; platphorm owns it

#include <transphorm/jit_emitter_self.h>   // JitSelfEmitResult: what a code dump keeps per function
#include <transphorm/program_image.h>

#include <vector>
#include <string>
#include <unordered_set>
#include <unordered_map>
#include <mutex>
#include <atomic>

// Forward declarations
struct IR;
struct Function;
class Interpreter;
struct JitEmitContext;

// The frame a function's emitted prologue builds, as an unwind table describes it: the JIT's
// RtlAddFunctionTable / __register_frame registration and an AOT image's .pdata alike. Owns
// the save lists; desc() points into them, so it is valid while this lives.
struct FunctionFrame {
    size_t stackSize = 0;
    bool   frameless = false;
    bool   noFrameAlloc = false;
    std::vector<JitGprSave> gprSaves;       // PUSHed callee-saves, in push order
    std::vector<JitXmmSave> xmmSaves;
    std::vector<JitGprSave> gprSlotSaves;   // legacy allocator: MOV-saved to slots
    JitFrameDesc desc() const;
};
FunctionFrame describeFunctionFrame(const Function& func);

// Encode `func`'s bytes with the emit context's lowering decisions: the pre-emit passes,
// the self-emitter, then `func` restored to the IR it had. Places nothing; the result's
// fixups say where every address field is. The JIT places it (JitCompiler::placeEmitted);
// an AOT image writes it into an object.
JitSelfEmitResult emitFunction(Function& func, JitEmitContext& emitCtx);

// ============================================================================
// JitCompiler - Orchestrates JIT Compilation
// ============================================================================

class JitCompiler {
public:
    JitCompiler();
    ~JitCompiler();

    // Non-copyable
    JitCompiler(const JitCompiler&) = delete;
    JitCompiler& operator=(const JitCompiler&) = delete;

    // Initialize FASM backend. Returns false if FASM DLL not available.
    bool init();

    // Set the interpreter pointer (needed for JIT→interpreter trampolines).
    void setInterpreter(Interpreter* interp) { interp_ = interp; }

    // The image this compiler produces into. Required before any
    // function is compiled: its symbols, and later its code, belong to that image.
    void setImage(ProgramImage* image) { image_ = image; }
    ProgramImage& targetImage();

    // Enable instruction tracing in JIT-compiled code.
    void setTrace(bool trace) { trace_ = trace; }

    // Counts returned from compileAll — surfaces the JIT/trampoline split
    // so the pipeline-timings summary can report how much of the program
    // was actually JIT-compiled vs. stayed on the interpreter path.
    struct CompileStats {
        int compiled = 0;       // Successfully JIT-compiled to native code
        int trampolined = 0;    // Fell back to FASM trampoline → interpreter
        int totalFunctions = 0; // Total functions seen (upper bound)
        // Loop B: per-function emit CPU (emitForPlacement wall on each worker)
        // SUMMED across the compile-pool threads. Under parallel this EXCEEDS the
        // Pass-2 emit wall -- it is the emit's contribution to the CPU/Wall
        // parallel-speedup ratio (Runtime::printTimings). Always populated.
        uint64_t emitCpuNs = 0;
    };

    // Build dispatch table and JIT-compile all eligible functions.
    CompileStats compileAll(IR& ir);

    // Check if a function is eligible for JIT compilation
    static bool isEligible(const Function& func, TypeRegistry& types);

    // Access the dispatch table
    JitFunctionTable& functionTable() { return targetImage().dispatch; }

    // Code dump (`dump-code`): make the next compileAll keep, for every function it places,
    // the listing and the fields whose value depends on where things landed. Capture only;
    // the code compiled is the code a run gets.
    void captureCodeDump() { captureCodeDump_ = true; }

    // What compileAll placed, as it stands after Pass 4: `asmListing` renders each
    // function's listing, else its bytes in hex with one `; reloc` line per address or
    // rel32 field. Imported functions only with `includeImported`.
    std::string renderCodeDump(const IR& ir, bool asmListing, bool includeImported) const;

    // Get the marshal stub for interpreter→JIT calls with mixed GPR/XMM args.
    // Signature: int64_t stub(MarshalCtx* ctx)
    void* getMarshalStub() const { return marshalStub_; }

    // Publish a trampoline-only dispatch table for a
    // JIT-disabled run, so every funcId has a native entry point in both
    // engines. Returns the trampoline count.
    int buildTrampolineTable(IR& ir);

    // The image's executable pages. Every stub, trampoline and function this compiler emits
    // lands here, so the code lives exactly as long as its image.
    CodeCache& codeCache() { return targetImage().code; }

private:
    Interpreter* interp_ = nullptr;
    ProgramImage* image_ = nullptr;

    // Code dump: what placeEmitted kept for each placed function, plus the indirect
    // call sites Pass 4 rewrote in it (byte offset, callee funcId).
    struct PlacedCode {
        std::string listing;
        std::vector<JitSelfEmitResult::ListingMark> marks;
        std::vector<Fixup> fixups;
        std::vector<std::pair<uint32_t, uint32_t>> patchedIndirect;
    };
    bool captureCodeDump_ = false;
    std::mutex placedMutex_;   // placeEmitted's; compileAll calls it serially, others may not
    std::unordered_map<const Function*, PlacedCode> placed_;
    void* marshalStub_ = nullptr;
    bool ready_ = false;     // Set by init() : marshal stub generated successfully.
    bool trace_ = false;

    // The emit half of JIT-compiling `func`: its bytes and fixups in `out`, not yet placed,
    // and `emitCtx` the context placeEmitted resolves them against. False when the JIT is
    // not ready. Runs on Loop B's workers; compileAll places the results in work order.
    bool emitForPlacement(Function& func, JitEmitContext& emitCtx, JitSelfEmitResult& out);
    // The JIT's placing half: copy emitted bytes into the code cache, apply their fixups,
    // queue Pass 4's sites, register unwind and symbols.
    void* placeEmitted(Function& func, JitSelfEmitResult& selfRes, const JitEmitContext& emitCtx);

    // Generate a FASM trampoline stub for a non-JIT function.
    // The trampoline bridges from native calling convention to the interpreter.
    void* generateTrampoline(Function& func);

    // Generate the universal marshal stub for interpreter→JIT calls.
    void* generateMarshalStub();

    // Trampoline template caching.
    // Compiled once via FASM; stamped out via memcpy + patch for each function.
    void* trampolineTemplate_ = nullptr;
    size_t trampolineTemplateSize_ = 0;
    size_t trampolinePatchOffset_ = 0;  // Offset of Function* sentinel in template
    bool buildTrampolineTemplate();

    // Direct-call patching.
    // A recorded 16-byte indirect CALL sequence in already-placed JIT code,
    // awaiting rewrite to `call rel32` once the dispatch table is final.
    struct PendingDirectCall {
        void*    site;          // Direct: the `E8` byte ; Indirect: the movabs
        uint32_t calleeFuncId;  // dispatch-table index of the callee
        bool     direct;        // true: 5-byte E8 placeholder (stamp rel32 only)
                                // false: 16-byte indirect (overwrite to E8+NOP)
        // The function this site was emitted INTO. Only the unlinked-target
        // guard reads it, so that error can say where the call was made from.
        const Function* caller;
    };
    std::vector<PendingDirectCall> pendingDirectCalls_;
    // Guards the per-function append to pendingDirectCalls_ when Loop B (emit) runs
    // on worker threads. Locked once per function,
    // not per reloc; drained serially in patchDirectCalls (Pass 4, after the join).
    std::mutex pendingDirectCallsMutex_;

    // funcIds that are JIT-compiled (receive a final setEntry) in the current
    // compileAll -- the direct-call eligible set. Populated in compileAll Pass 1 ; pointed at by
    // JitEmitContext::jitDirectCallFuncIds on real-address compiles.
    std::unordered_set<uint32_t> jitEligibleFuncIds_;

    // Pass 4 of compileAll: rewrite each recorded indirect CALL to a direct
    // `call rel32` when the callee's final entry is in rel32 range. Returns
    // the number of sites patched. Skipped entirely when PHORM_NO_DIRECT_CALL
    // is set (off-switch; default on).
    int patchDirectCalls();
};

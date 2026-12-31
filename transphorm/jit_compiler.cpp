#include <transphorm/jit_compiler.h>

#include <inphorm/encode_dispatch.h>   // emit_synth / emit_instr / emit_jcc_label

#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/coroutine_runtime.h>
#include <platphorm/flat_map.h>
#include <platphorm/fnv1a.h>                     // layoutKeyOf: func-base-salt
#include <platphorm/jit_debug.h>
#include <platphorm/jit_unwind.h>
#include <platphorm/native_library.h>           // phorm_unresolved_extern_trap
#include <platphorm/phorm_asan.h>               // PHORM_ASAN_POISON / _UNPOISON: hand-mapped pages
#include <platphorm/profile_scope.h>              // PHORM_PROFILE_COMPILER: thread-accounted JIT compile/emit scopes
#include <platphorm/runtime_helpers.h>
#include <platphorm/runtime_io.h>
#include <platphorm/signal_runtime.h>
#include <platphorm/thread_runtime.h>

#include <transphorm/bump_arena.h>                  // snapshot arena (BumpArena / BumpAlloc), Loop B
#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>
#include <transphorm/compile_timing.h>            // job-record timing: Emit (Loop B) jobs
#include <transphorm/emit_pass_timer.h>            // PHORM_EMIT_TIMINGS: per-module emitter step breakdown
#include <transphorm/fixup.h>                      // callNoteText: the Pass 4 call line
#include <transphorm/interpreter.h>
#include <transphorm/intrinsic_natives.h>
#include <transphorm/ir_core.h>
#include <transphorm/jit_emit_context.h>          // JitEmitContext
#include <transphorm/jit_emitter_self.h>
#include <transphorm/lsp_intrinsics.h>
#include <transphorm/macro_intrinsics.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>               // kNoUnwind + JIT flags
#include <transphorm/symbols.h>                    // sym::NO_MODULE (script/synthetic funcs)
#include <transphorm/type_registry.h>
#include <transphorm/work_stealing_pool.h>         // compilePoolDispatch (Loop B on the WS pool)

#include <transphorm/cfg/analyses/vreg_audit.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/emit_passes.h>
#include <transphorm/cfg/transforms/lea_base_fold.h>

#include <chrono>                        // compile-timing (PHORM_COMPILE_TIMINGS)
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

// The hand-built stubs spell their instructions with the compiler's factories; this
// emits one through the single bridge to the encoder.
static bool emitIR(const Instruction& in, MachBuffer& mb) {
    return emit_instr(toEncoder(in), mb);
}

// ASan doesn't track VirtualAlloc/mmap -- (un)poison explicitly so the shadow
// matches the executable pages we hand-manage (PHORM_ASAN_POISON / _UNPOISON,
// phorm_asan.h). UNPOISON a range before MEM_RELEASE: the next mapping at those
// addresses may be code that never sets its own shadow (the Windows heap).

// ============================================================================
// CodeCache
// ============================================================================

// High-level compile-timing helper (used only at the kCompileTimings call sites).
static inline uint64_t pcNowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

// Loop B per-step contention diagnostic : summed step CPU across worker threads
// (gated by kCompileTimings, reset per compileAll). Lock-free -- one fetch_add
// per step per function -- so it measures the steps without serializing them.
std::atomic<uint64_t> g_stepSnapNs{0}, g_stepPassNs{0}, g_stepEmitNs{0};


// A function's identity for func-base-salt: its name, which is the same in every run
// (an ISymbol index is not).
static uint64_t layoutKeyOf(const Function& func) {
    const char* name = func.name.c_str();
    return fnv1a64(name, std::strlen(name));
}

// func-base-salt: a salted function starts on a fresh kSaltSpan boundary plus a gap of
// whole base alignments in [0, kSaltSpan), drawn from (seed, function). Its offset
// within its 4 KB page -- what alignment, the uop cache and the branch predictor index
// on -- then depends on the salt alone, not on the size of everything placed before
// it, so two arms that share a seed place every unchanged function identically there.
// Each seed is a different layout, and an A/B across seeds measures a change against
// the spread placement alone produces (Curtsinger & Berger, STABILIZER, ASPLOS 2013).
constexpr size_t kSaltSpan = 4096;

static bool funcBaseSalted(uint64_t layoutKey) {
    static const int seed = kFuncBaseSalt.asInt();
    return seed >= 0 && layoutKey != 0;
}

static size_t funcBaseSaltPad(uint64_t layoutKey, size_t baseAlign) {
    static const int seed = kFuncBaseSalt.asInt();
    if (!funcBaseSalted(layoutKey)) return 0;
    uint64_t h = layoutKey ^ (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 29;
    return static_cast<size_t>(h % (kSaltSpan / baseAlign)) * baseAlign;
}

void* CodeCache::allocate(size_t codeSize, uint64_t layoutKey) {
    // Serialise the page bump / arena commit for parallel Loop B (emit). Cheap +
    // uncontended when compiling serially.
    std::lock_guard<std::mutex> allocLock(allocMutex_);

    // Reserve a trailing scratch area (UNWIND_INFO + RUNTIME_FUNCTION
    // for Windows x64 SEH, on Windows; ignored elsewhere). The area must
    // live in the SAME executable allocation as the code so the unwind
    // info's RVA from the function's BaseAddress fits in u32 — heap-
    // allocated metadata can land far away from VirtualAlloc'd code
    // pages and overflow.  See platphorm/jit_unwind.h.
    const size_t bumpBytes = codeSize + JIT_UNWIND_TRAILING_BYTES;

    // 32-byte function-base alignment. Page bases from
    // _aligned_malloc are already page-aligned (>= 4096), so the FIRST
    // function in a page is 32-aligned for free. Subsequent functions
    // need an explicit 32-byte bump so intra-function `align 32` (the
    // innermost-hot loop align target) is honored at runtime.
    // Flag-controlled so we can sweep 32 / 64 / 128 / 256 / 512 for
    // alignment-sensitivity A/Bs. Default 32 matches RyuJIT / V8 / Intel
    // guidance for innermost hot-loop 32B alignment. Must be a power
    // of two >= 32 so the (bumpBytes + kFA - 1) & ~(kFA - 1) math below
    // stays correct; anything else is an author bug and throws.
    static const int cli = kFuncBaseAlignFlag.asInt();
    if (cli < 32 || (cli & (cli - 1)) != 0) {
        throw std::runtime_error(
            std::string("CodeCache::allocate: PHORM_FUNC_BASE_ALIGN=") +
            std::to_string(cli) +
            " ; must be a power of two >= 32");
    }
    const size_t kFuncBaseAlign = static_cast<size_t>(cli);
    const size_t alignedBump =
        (bumpBytes + (kFuncBaseAlign - 1)) & ~static_cast<size_t>(kFuncBaseAlign - 1);
    const size_t saltPad = funcBaseSaltPad(layoutKey, kFuncBaseAlign);
    const size_t placedBytes = saltPad + alignedBump;

    // Find existing page with space. Round the page's used cursor up
    // to the function-base alignment before placing the new code -- the
    // previous function's bumpBytes was 32-aligned, so this is a no-op
    // in the steady state, but it's defensive against any path that
    // could have left a sub-32-aligned cursor.
    const size_t cursorAlign = funcBaseSalted(layoutKey) ? kSaltSpan : kFuncBaseAlign;
    for (auto& page : pages) {
        const size_t alignedUsed =
            (page.used + (cursorAlign - 1)) & ~static_cast<size_t>(cursorAlign - 1);
        if (alignedUsed + placedBytes <= page.size) {
            void* ptr = static_cast<char*>(page.base) + alignedUsed + saltPad;
            page.used = alignedUsed + placedBytes;
            return ptr;
        }
    }

    // New page needed. Round the page size up to a power of 2 (PAGE_SIZE, or
    // placedBytes for an over-sized single function). Both the arena commit and
    // the standalone `_aligned_malloc` fallback want a power-of-2-sized, page-
    // aligned chunk.
    size_t pageSize = (placedBytes > PAGE_SIZE) ? placedBytes : PAGE_SIZE;
    if ((pageSize & (pageSize - 1)) != 0) {
        size_t p = 1;
        while (p < pageSize) p <<= 1;
        pageSize = p;
    }

    // Small code model (see CodeCache in jit_compiler.h): commit the next page
    // inside ONE contiguous reservation so the whole code cache stays < 2 GB and
    // an in-module `call rel32` always reaches. Reserve the arena lazily -- address
    // space only, no physical commit until the per-page MEM_COMMIT below. Pages
    // are committed PAGE_EXECUTE_READWRITE; UNPOISON_REGION keeps ASan's shadow
    // consistent for the hand-managed executable memory.
#ifdef _WIN32
    if (!arenaBase_) {
        arenaBase_ = VirtualAlloc(nullptr, ARENA_RESERVE, MEM_RESERVE, PAGE_NOACCESS);
        arenaReserved_  = arenaBase_ ? ARENA_RESERVE : 0;
        arenaCommitted_ = 0;
    }
    if (arenaBase_ && arenaCommitted_ + pageSize <= arenaReserved_) {
        void* base = static_cast<char*>(arenaBase_) + arenaCommitted_;
        if (VirtualAlloc(base, pageSize, MEM_COMMIT, PAGE_EXECUTE_READWRITE)) {
            arenaCommitted_ += pageSize;
            PHORM_ASAN_UNPOISON(base, pageSize);
            phorm_track_external_alloc(base, pageSize);  // register code page with the alloc tracker (captures this commit's call-site)
            pages.push_back({base, pageSize, placedBytes, /*fromArena=*/true});
            return static_cast<char*>(base) + saltPad;
        }
        // Commit failed -> fall through to a standalone page.
    }
    // Fallback: reservation failed or the arena is exhausted (code volume past
    // ARENA_RESERVE -- never the test suite). This page may land > 2 GB from the
    // arena, so an in-module rel32 to/from a function here can overflow;
    // patchDirectCalls guards that. Heap-allocated so ASan still tracks it.
    {
        void* base = _aligned_malloc(pageSize, pageSize);
        if (!base) return nullptr;
        DWORD oldProtect;
        if (!VirtualProtect(base, pageSize, PAGE_EXECUTE_READWRITE, &oldProtect)) {
            _aligned_free(base);
            return nullptr;
        }
        PHORM_ASAN_UNPOISON(base, pageSize);
        phorm_track_external_alloc(base, pageSize);  // register code page with the alloc tracker (captures this commit's call-site)
        pages.push_back({base, pageSize, placedBytes, /*fromArena=*/false});
        return static_cast<char*>(base) + saltPad;
    }
#else
    if (!arenaBase_) {
        void* r = mmap(nullptr, ARENA_RESERVE, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        arenaBase_ = (r == MAP_FAILED) ? nullptr : r;
        arenaReserved_  = arenaBase_ ? ARENA_RESERVE : 0;
        arenaCommitted_ = 0;
    }
    if (arenaBase_ && arenaCommitted_ + pageSize <= arenaReserved_) {
        void* base = static_cast<char*>(arenaBase_) + arenaCommitted_;
        if (mprotect(base, pageSize, PROT_READ | PROT_WRITE | PROT_EXEC) == 0) {
            arenaCommitted_ += pageSize;
            PHORM_ASAN_UNPOISON(base, pageSize);
            // Register with the alloc tracker, exactly as the Win32 arm does.
            // freeAll() unregisters EVERY page unconditionally, so an
            // unregistered commit here is an unbalanced free -- reported as
            // "pointer ... was never allocated" the moment the tracker is
            // compiled in.
            phorm_track_external_alloc(base, pageSize);
            pages.push_back({base, pageSize, placedBytes, /*fromArena=*/true});
            return static_cast<char*>(base) + saltPad;
        }
    }
    {
        void* base = aligned_alloc(pageSize, pageSize);
        if (!base) return nullptr;
        if (mprotect(base, pageSize, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
            free(base);
            return nullptr;
        }
        PHORM_ASAN_UNPOISON(base, pageSize);
        phorm_track_external_alloc(base, pageSize);   // twin of the arena path above
        pages.push_back({base, pageSize, placedBytes, /*fromArena=*/false});
        return static_cast<char*>(base) + saltPad;
    }
#endif
}

void CodeCache::freeAll() {
    // Drop SEH unwind registrations first — they reference RUNTIME_
    // FUNCTION + UNWIND_INFO storage owned by the unwind module, but
    // they POINT INTO these pages (BaseAddress = function start), so
    // freeing the pages without first calling RtlDeleteFunctionTable
    // leaves the OS unwinder consulting freed memory if any later
    // exception fires before the next code-cache reset reinstalls it.
    unregisterAllJitFunctionUnwind();
    // Balance the phorm_track_external_alloc registered at each page commit so the
    // alloc tracker's live set stays consistent; captures freeAll's call-site as the
    // page's free-site (queryable via phorm_dbg_query_code_ptr).
    for (auto& page : pages)
        phorm_track_external_free(page.base);
    for (auto& page : pages) {
        if (page.fromArena) continue;   // released en masse with the arena below
#ifdef _WIN32
        _aligned_free(page.base);
#else
        free(page.base);
#endif
    }
    pages.clear();

    // Release the one arena reservation (a single call frees its reserved +
    // committed range). The committed span goes back addressable, for whoever the
    // OS hands these addresses to next (phorm_asan.h).
    if (arenaBase_) {
        if (arenaCommitted_) PHORM_ASAN_UNPOISON(arenaBase_, arenaCommitted_);
#ifdef _WIN32
        VirtualFree(arenaBase_, 0, MEM_RELEASE);
#else
        munmap(arenaBase_, arenaReserved_);
#endif
        arenaBase_ = nullptr;
    }
    arenaReserved_  = 0;
    arenaCommitted_ = 0;
}

CodeCache::~CodeCache() {
    freeAll();
}

// ============================================================================
// JIT function registration
// ============================================================================

namespace {

// Records the JIT function's address range in its image's symbols (crash reports and the
// allocation tracker name native frames through them) AND registers Windows x64
// unwind metadata so C++ throws can unwind cleanly through this frame
// instead of SEGVing the unwinder.
//
// Prologue shape after the reg-alloc save-to-slot conversion:
//
//   push rbp                          ; offset 1
//   mov rbp, rsp                      ; offset 4
//   sub rsp, stackSize                ; offset 4 + (4 or 7) (omitted if 0)
//   mov [rbp-S1], reg1                ; per-save (4 or 7 bytes)
//   mov [rbp-S2], reg2                ; ...
//
// Callee-saved GPRs are PUSHed (push order in func.frameBuilder.gprCsr)
// and flow into UNWIND_INFO via UWOP_PUSH_NONVOL; callee-saved XMMs are
// MOVAPS'd to 16-byte RBP-relative slots (func.frameBuilder.xmmCsr,
// (reg,offset) pairs) and flow in via UWOP_SAVE_XMM128 (offset/16, so the
// slot is 16-byte aligned; no 8-byte XMM unwind code exists). The legacy
// allocator's MOV-to-slot GPR saves (func.gprSaveSlots) flow in via
// UWOP_SAVE_NONVOL.
// Serializes the PHORM_DUMP_PLACEMENT lines across Loop B (emit) worker threads;
// ImageSymbols locks its own map.
std::mutex g_jitRegisterMutex;

void registerJitFunc(ImageSymbols& symbols, void* code, size_t size, const char* name,
                      const Function& func, void* regionBase) {
    symbols.add(code, size, name);
    {
        // The unwind build below writes per-function inline memory + does a brief
        // batch-append under jit_unwind's own lock, so it runs OUTSIDE this mutex
        // to parallelize under Loop B.
        std::lock_guard<std::mutex> regLock(g_jitRegisterMutex);
        auto start = reinterpret_cast<uintptr_t>(code);

        // PHORM_DUMP_PLACEMENT: emit each placed function's absolute address,
        // ASLR-invariant region offset, and size so an off-vs-on diff can see
        // whether a codegen flag moved a function or changed its size. Under
        // the mutex so lines don't interleave across Loop-B threads. Sort by
        // the `off=` column to compare two runs (compile order is parallel).
        static const bool dumpPlacement = kDumpPlacement.asBool();
        if (dumpPlacement) {
            uintptr_t base = reinterpret_cast<uintptr_t>(regionBase);
            const char* mod = (func.callable && !func.callable->module.empty())
                                  ? func.callable->module.c_str() : "?";
            const char* mangled = func.callable
                                  ? func.callable->mangledName.c_str()
                                  : (name ? name : "?");
            std::fprintf(stderr,
                "[PLACEMENT] abs=0x%016llx off=0x%08llx m32=%2llu size=%-5zu %s::%s\n",
                (unsigned long long)start,
                (unsigned long long)(base ? start - base : 0),
                (unsigned long long)(start & 31u), size, mod, mangled);
        }
    }

    // kNoUnwind (declared above): skip the RtlAddFunctionTable registration.
    // Default off, forced on under ASan. Also a bisect aid -- a crash that
    // DISAPPEARS with this on is unwind-metadata's fault,
    // one that PERSISTS is elsewhere.
    static const bool noUnwind = kNoUnwind.asBool();
    if (noUnwind) {
        noteJitFunctionUnwindFiltered(name ? name : "?",
                                       "PHORM_NO_UNWIND env gate");
        return;
    }

    const FunctionFrame frame = describeFunctionFrame(func);
    registerJitFunctionUnwind(code, size, frame.desc(), name ? name : "?", regionBase);
}
} // namespace

FunctionFrame describeFunctionFrame(const Function& func) {
    FunctionFrame f;
    // GPR callee-saves are PUSHed (push order = frameBuilder.gprCsr),
    // not stored to RBP-relative slots — so feed the push order and let
    // jit_unwind emit UWOP_PUSH_NONVOL. `rbpOffset` is unused for pushes.
    f.gprSaves.reserve(func.frameBuilder.gprCsr.size());
    for (int8_t reg : func.frameBuilder.gprCsr) f.gprSaves.push_back({reg, 0});

    // XMM callee-saves are MOVAPS'd to fixed RBP-relative slots (no
    // `push xmm` exists) — feed (reg, offset) pairs from frameBuilder.xmmCsr
    // (both allocators publish there) and let jit_unwind emit UWOP_SAVE_XMM128.
    f.xmmSaves.reserve(func.frameBuilder.xmmCsr.size());
    for (auto& s : func.frameBuilder.xmmCsr) f.xmmSaves.push_back({s.first, s.second});

    // Legacy allocator ONLY: callee-saved GPRs it MOV-saves to frame slots
    // (func.gprSaveSlots, (reg, rbpOffset)) rather than PUSHing. The SSA path
    // leaves this empty (it PUSHes via frameBuilder.gprCsr -> gprSaves above).
    // These must be described in the unwind info or a C++ throw unwinding through
    // a legacy JIT frame can't restore them and corrupts the caller's callee-saves.
    f.gprSlotSaves.reserve(func.gprSaveSlots.size());
    for (auto& s : func.gprSaveSlots) f.gprSlotSaves.push_back({s.first, s.second});

    f.stackSize = func.stackSize;
    f.frameless = func.useRspAddressing;
    // Does the emitted prologue actually allocate? Two independent ways it can
    // fail to, and the unwind table must describe whichever happened or a throw
    // unwinding through this frame lands on the wrong RSP.
    //
    //  1. `emitElideLeafFrame` deleted the SUB (`leaf-no-frame`). That happens
    //     on the emit snapshot, which is RESTORED before we get here, so the
    //     entry block below is no evidence -- the SUB is back in it. The pass
    //     records the fact on the Function instead. This also covers the
    //     template-cache path, which skips emit entirely: that cache is keyed by
    //     `Function*`, so a hit means this same object was emitted earlier in
    //     this process and the flag is still the right answer for those bytes.
    //  2. The prologue simply has no SUB to begin with. Read the actual entry
    //     block for that rather than inferring it from stackSize.
    f.noFrameAlloc = func.emitElidedFrameAlloc;
    if (!f.noFrameAlloc && func.entryBlock) {
        f.noFrameAlloc = true;
        for (const auto& in : func.entryBlock->instructions) {
            if (in.op == Op::SUB_RI && in.rd == physGpr(x64::RSP)) { f.noFrameAlloc = false; break; }
        }
    }
    return f;
}

JitFrameDesc FunctionFrame::desc() const {
    JitFrameDesc d;
    d.stackSize       = stackSize;
    d.frameless       = frameless;
    d.noFrameAlloc    = noFrameAlloc;
    d.gprSaves        = gprSaves.empty() ? nullptr : gprSaves.data();
    d.numGprSaves     = gprSaves.size();
    d.xmmSaves        = xmmSaves.empty() ? nullptr : xmmSaves.data();
    d.numXmmSaves     = xmmSaves.size();
    d.gprSlotSaves    = gprSlotSaves.empty() ? nullptr : gprSlotSaves.data();
    d.numGprSlotSaves = gprSlotSaves.size();
    return d;
}

// ============================================================================
// JitFunctionTable
// ============================================================================

void JitFunctionTable::buildFromIR(IR& ir) {
    // Allocate entries[] sized by the registry's funcId count
    // (funcIds are assigned by CallableRegistry during IRGen)
    uint32_t numIds = ir.callables.numFuncIds();
    resize(numIds, nullptr);
    // Actor code's indirect calls reach a function's charging version where it has one.
    for (const auto& ci : ir.callables.allCallables())
        if (ci && ci->actorCharging && ci->funcId < actorIds.size() &&
            ci->actorCharging->funcId != UINT32_MAX)
            actorIds[ci->funcId] =
                reinterpret_cast<void*>(static_cast<uintptr_t>(ci->actorCharging->funcId));

    // Populate the body funcId → frame-destructor funcId map for the
    // runtime destroy/kill paths. Each __frame_dtor_<bodyName> synthesized
    // by IRGen names the body it cleans up.
    phorm_clear_frame_dtor_map();
    for (auto& func : ir.functions) {
        if (!func || func->funcId == UINT32_MAX) continue;
        const Function* body = frameDtorBodyOf(*func, ir.callables);
        if (body && body->funcId != UINT32_MAX) phorm_set_frame_dtor(body->funcId, func->funcId);
    }

    // Resolve extern symbols into their dispatch entries.
    for (const auto& [funcId, ext] : ir.callables.externsByFuncId()) {
        if (funcId >= entries.size()) resize(funcId + 1, nullptr);
        if (!ext->funcPtr) ir.callables.resolveExtern(ext);
        // Unresolved on this platform: a trap, so a CALL fails cleanly (diagnosed abort)
        // instead of jumping to a null entry (RIP=0 SIGSEGV). Lazy like the interpreter --
        // declaring an extern the program never calls stays fine.
        entries[funcId] = ext->funcPtr ? ext->funcPtr
                                       : reinterpret_cast<void*>(&phorm_unresolved_extern_trap);
        ext->funcId = funcId;  // Sync cached funcId
        JIT_DEBUG_PRINT("Extern '%s' -> funcId %u\n", ext->name.c_str(), funcId);
    }

    // Dispatch entries for intrinsics and native callables.
    auto intrinsics = ir.callables.getIntrinsicDispatchInfo();
    for (const auto& info : intrinsics) {
        // NATIVE kind carries the address directly; INTRINSIC kind uses name lookup
        void* addr = info.nativeFn;
        bool unboundForeign = false;
        if (!addr) {
            if (const IntrinsicNative* native = findIntrinsicNative(info.mangledName, info.shortName)) {
                addr = native->addr;
            } else if (info.isNative) {
                // A late-bound foreign function whose address has not arrived
                // yet. Its slot is reserved, so it must be FILLED -- leaving it
                // null would make an unbound call jump to address 0 instead of
                // reporting itself. bindNative overwrites this later.
                addr = reinterpret_cast<void*>(&phorm_unbound_foreign_trap);
                unboundForeign = true;
            } else {
                continue;   // an intrinsic this build has no native for
            }
        }

        // Ensure entries vector is large enough
        if (info.funcId >= entries.size()) {
            resize(info.funcId + 1, nullptr);
        }

        entries[info.funcId] = addr;

        // Stash the runtime helper address on the canonical CallableInfo
        // so JIT emit paths (e.g. CORO_YIELD) can resolve via builtins()
        // without a name lookup. NOT for an unbound foreign slot: jitCode is
        // read as "the real implementation", and handing out the trap address
        // would let an emit path bake a call to the diagnostic as though it
        // were the function.
        if (!unboundForeign) {
            if (auto* callable = ir.callables.getByFuncId(info.funcId)) {
                callable->jitCode = addr;
            }
        }

        JIT_DEBUG_PRINT("Intrinsic '%s' -> funcId %u, native %p\n",
                        info.mangledName.c_str(), info.funcId, addr);
    }
}

void JitFunctionTable::resize(size_t n, void* fill) {
    const size_t before = actorIds.size();
    entries.resize(n, fill);
    actorIds.resize(n, nullptr);
    for (size_t id = before; id < n; ++id)
        actorIds[id] = reinterpret_cast<void*>(static_cast<uintptr_t>(id));
}

void* JitFunctionTable::getEntry(uint32_t funcId) const {
    if (funcId >= entries.size()) return nullptr;
    return entries[funcId];
}

void JitFunctionTable::setEntry(uint32_t funcId, void* code) {
    if (funcId < entries.size()) {
        entries[funcId] = code;
    }
}

// The table that most recently published itself, and the growth hook the
// runtime calls when a funcId is minted at runtime.
//
// A raw pointer to a table owned by a JitCompiler, which is why it is cleared by
// IDENTITY in ~JitCompiler exactly as the published base is: an Interpreter can die
// while the process runs on, so this would otherwise outlive its table and the
// next growth would write through a dangling pointer.
static JitFunctionTable* g_publishedTable = nullptr;

static void growPublishedDispatchTable(uint32_t newCount) {
    if (!g_publishedTable) return;
    if (newCount <= g_publishedTable->size()) return;
    // Fill with the unbound trap rather than null: a slot minted but not yet
    // bound must diagnose, never jump to 0. Same rule the reserved slots follow.
    g_publishedTable->resize(newCount, reinterpret_cast<void*>(&phorm_unbound_foreign_trap));
    // The BASE is unchanged -- StableSlotArray never moves it -- so
    // this republishes only to move the bounds-check count.
    phorm_set_jit_dispatch_table(g_publishedTable->basePtr(),
                                 static_cast<uint32_t>(g_publishedTable->size()));
}

// Publish the table plus the growth hook together, so the count, the base and
// the grower can never describe different tables.
static void publishDispatchTable(JitFunctionTable& table) {
    g_publishedTable = &table;
    phorm_set_jit_dispatch_table(table.basePtr(),
                                 static_cast<uint32_t>(table.size()));
    phorm_set_jit_dispatch_grower(&growPublishedDispatchTable);
}

// ============================================================================
// StableSlotArray
// ============================================================================

StableSlotArray::~StableSlotArray() {
    if (!slots_) return;
    // The slots past the logical end are poisoned (resize), and that must not
    // outlive the reservation: unpoison before releasing, as CodeCache does
    // for its arena before MEM_RELEASE.
    if (committedBytes_) PHORM_ASAN_UNPOISON(slots_, committedBytes_);
#ifdef _WIN32
    VirtualFree(slots_, 0, MEM_RELEASE);
#else
    munmap(slots_, reservedBytes_);
#endif
    slots_ = nullptr;
    size_ = committedBytes_ = reservedBytes_ = 0;
}

void StableSlotArray::resize(size_t n, void* fill) {
    if (n <= size_) {
        // Shrink is logical only. Re-poison what leaves the live range so a
        // stale funcId writing there is still caught.
        if (n < size_) {
            PHORM_ASAN_POISON(slots_ + n, (size_ - n) * sizeof(void*));
            size_ = n;
        }
        return;
    }

    // Reserve on first use. Address space only -- no committed pages, so this
    // is nearly free and the base is fixed for the life of the table.
    if (!slots_) {
#ifdef _WIN32
        slots_ = static_cast<void**>(
            VirtualAlloc(nullptr, RESERVE_BYTES, MEM_RESERVE, PAGE_NOACCESS));
#else
        void* r = mmap(nullptr, RESERVE_BYTES, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        slots_ = (r == MAP_FAILED) ? nullptr : static_cast<void**>(r);
#endif
        if (!slots_) {
            throw std::runtime_error(
                "StableSlotArray: could not reserve " +
                std::to_string(RESERVE_BYTES) + " bytes of address space for the "
                "JIT dispatch table");
        }
        reservedBytes_ = RESERVE_BYTES;
    }

    const size_t needBytes = n * sizeof(void*);
    if (needBytes > reservedBytes_) {
        // Not a resource exhaustion to work around: 8M funcIds means something
        // is minting them in a loop that never terminates.
        throw std::runtime_error(
            "StableSlotArray: dispatch table needs " + std::to_string(n) +
            " entries, past the " + std::to_string(reservedBytes_ / sizeof(void*)) +
            " the table reserves");
    }

    if (needBytes > committedBytes_) {
        size_t want = ((needBytes + COMMIT_CHUNK - 1) / COMMIT_CHUNK) * COMMIT_CHUNK;
        if (want > reservedBytes_) want = reservedBytes_;
        char* from = reinterpret_cast<char*>(slots_) + committedBytes_;
        const size_t addBytes = want - committedBytes_;
#ifdef _WIN32
        if (!VirtualAlloc(from, addBytes, MEM_COMMIT, PAGE_READWRITE)) {
            throw std::runtime_error("StableSlotArray: could not commit dispatch-table pages");
        }
#else
        if (mprotect(from, addBytes, PROT_READ | PROT_WRITE) != 0) {
            throw std::runtime_error("StableSlotArray: could not commit dispatch-table pages");
        }
#endif
        // Freshly committed pages stay POISONED. Only the slots that enter the
        // logical range below are unpoisoned, so the region past the end acts as
        // a redzone instead of being silently writable.
        PHORM_ASAN_POISON(from, addBytes);
        committedBytes_ = want;
    }

    PHORM_ASAN_UNPOISON(slots_ + size_, (n - size_) * sizeof(void*));
    for (size_t i = size_; i < n; ++i) slots_[i] = fill;
    size_ = n;
}

void** JitFunctionTable::basePtr() {
    // Genuinely stable now: StableSlotArray never moves its base, which is what
    // lets emitted code bake this address and slot addresses derived from it.
    return entries.data();
}

// ============================================================================
// JitCompiler
// ============================================================================

JitCompiler::JitCompiler() = default;

ProgramImage& JitCompiler::targetImage() {
    if (!image_)
        throw std::runtime_error("JitCompiler: compiling with no ProgramImage to produce into (setImage)");
    return *image_;
}

JitCompiler::~JitCompiler() = default;

JitFunctionTable::~JitFunctionTable() {
    // UNPUBLISH this table if it is the published one. `phorm_set_jit_dispatch_table`
    // hands out `basePtr()`, a pointer INTO this object, and a ProgramImage (which
    // owns it) can be a LOCAL of one run, freed at the end of it
    // while the global keeps pointing at it -- a later phorm_bind_jit_dispatch_entry
    // then writes 8 bytes into freed memory. Silent without ASan, because the freed
    // pages stay mapped.
    //
    // The null/bounds checks in the bind path cannot catch this: the stale pointer
    // is non-null and the funcId is in range. Only the table knows it has died.
    //
    // Guarded by IDENTITY rather than cleared unconditionally: a later image may
    // have published since, and clearing that one's table would break a live run.
    if (phorm_get_jit_dispatch_table() == basePtr()) {
        phorm_set_jit_dispatch_table(nullptr, 0);
    }
    // The growth hook holds a pointer to this table for the same reason and with
    // the same lifetime, so it needs the same identity-guarded teardown.
    if (g_publishedTable == this) {
        g_publishedTable = nullptr;
        phorm_set_jit_dispatch_grower(nullptr);
    }
}

bool JitCompiler::init() {
    if (ready_) return true;  // Already initialized
    marshalStub_ = generateMarshalStub();
    ready_ = (marshalStub_ != nullptr);
    if (ready_) {
        JIT_DEBUG_PRINT("JIT initialized (self-emit)\n");
    }
    return ready_;
}

// Build and publish a dispatch table containing ONLY
// trampolines, for a run where the JIT is disabled.
//
// Normally no table exists at all in that mode -- compileAll returns before
// publishing one, and is in fact never even called (both call sites sit inside
// `if (!jit_disabled())`). That absence is the sole reason the threadExecute /
// closureEnv* / tlsDtor / monitorThunk interpreter fallbacks exist. With a
// table present, every funcId has a native entry point in BOTH engines, which
// is the primitive an FFI `spawn_thread` needs.
//
// Deliberately NOT hung off compileAll: that is the JIT's own driver, and a
// funcId -> native table is not a JIT concept. This sits beside the
// marshal stub instead, which every interpreter builds unconditionally.
//
// Returns the number of trampolines built.
int JitCompiler::buildTrampolineTable(IR& ir) {
    if (!interp_) return 0;
    JitFunctionTable& table = functionTable();
    table.buildFromIR(ir);
    int built = 0;
    for (auto& func : ir.functions) {
        if (!func || func->funcId == UINT32_MAX) continue;
        if (table.getEntry(func->funcId) != nullptr) continue;
        if (func->blocks.empty() || !func->entryBlock) continue;
        if (void* tramp = generateTrampoline(*func)) {
            table.setEntry(func->funcId, tramp);
            ++built;
        }
    }
    publishDispatchTable(table);
    JIT_DEBUG_PRINT("trampoline-table: %d trampolines, no compiled bodies\n", built);
    return built;
}

bool JitCompiler::isEligible(const Function& func, TypeRegistry& /*types*/) {
    // Skip functions with no blocks.
    if (func.blocks.empty() || !func.entryBlock) return false;

    // Self-emit is the only backend. The single eligibility authority is
    // JitSelfEmitter::canEmit, derived from inphorm's SelfEmitKind plus the
    // runtime-op registry -- not a hand-maintained list, which drifts
    // unobserved and drops every function using a missed op onto the
    // interpreter.
    for (const auto& block : func.blocks) {
        for (const auto& instr : block->instructions) {
            if (!JitSelfEmitter::canEmit(instr.op)) {
                JIT_DEBUG_PRINT("  '%s' blocked by op %s\n",
                    func.name.c_str(), opToString(instr.op));
                return false;
            }
        }
    }
    return true;
}

bool JitCompiler::emitForPlacement(Function& func, JitEmitContext& emitCtx, JitSelfEmitResult& out) {
    if (!ready_) return false;
    PROFILE("JIT::compileFunction");   // per-function JIT compile (Loop B), thread-accounted

    // Job-record timing: this function's native self-emit is one Emit job (Loop B).
    compile_timing::JobScope _jtEmit(compile_timing::JobKind::Emit,
                                     func.callable ? func.callable->module : sym::NO_MODULE,
                                     func.name, func.funcId);

    // Attribute every emitter step below to this function's defining module
    // (sym::NO_MODULE for script / synthetic functions). PHORM_EMIT_TIMINGS-gated.
    emit_pass_timer::ModuleScope _emodTimer(
        func.callable ? func.callable->module : sym::NO_MODULE);

    emitCtx.funcTable = &functionTable();
    emitCtx.trace = trace_;
    emitCtx.captureListing = captureCodeDump_;

    // Direct-call eligibility. Enable
    // emit-time `E8 rel32` direct calls unless the off-switch is set. Pass
    // jitEligibleFuncIds_ so lower_call_direct can classify each target.
    // kNoDirectCall is the phorm_flags.h Flag (--flag no-direct-call).
    if (!kNoDirectCall) {
        emitCtx.jitDirectCallFuncIds = &jitEligibleFuncIds_;
    }
    if (interp_) {
        emitCtx.callables = &interp_->getProgram().callables;
        emitCtx.globalBase = const_cast<char*>(interp_->getGlobalMemory().data());
        emitCtx.rodataBase = const_cast<char*>(interp_->getRodataMemory().data());
        emitCtx.tableBase  = reinterpret_cast<uintptr_t>(functionTable().basePtr());
        emitCtx.actorIdsBase = reinterpret_cast<uintptr_t>(functionTable().actorIdsPtr());
        emitCtx.globalBytes = interp_->getGlobalMemory().size();
        emitCtx.rodataBytes = interp_->getRodataMemory().size();
        emitCtx.tableSlots  = functionTable().entries.size();
    }
    // base[module] resolution for a module-local GLOBAL_ADDR disp. The dep
    // block bases live in the per-store accumulator; the own block sits after them at ownGlobalBase.
    // lower_addr_sentinel bakes globalBase + base[globalModule] + disp -- the same layout that
    // assembled the buffer.
    if (interp_) {
        const CompileContext& gctx = interp_->getProgram().ctx;
        emitCtx.depBlockBase = &gctx.importBase;
        emitCtx.ownGlobalBase = gctx.importedTotalSize;
        // Same resolution for the per-thread TLS block.
        emitCtx.tlsBlockBase = &gctx.tlsBase;
        emitCtx.ownTlsBase = gctx.importedTlsTotalSize;
    }

    out = emitFunction(func, emitCtx);
    emitCtx.emitArena = nullptr;   // this worker's, reset by its next emit; placement reads none of it
    return true;
}

JitSelfEmitResult emitFunction(Function& func, JitEmitContext& emitCtx) {
    // Self-emit : encode bytes directly via the dispatcher into a MachBuffer.
    // The JIT-only pre-emission passes (emit_passes.h) mutate `func` in
    // place ; snapshot before so future consumers (interpreter, re-JIT,
    // pmod cache, debugger) see the canonical IR. emitLowerRuntimeOps
    // ADDS blocks (DROP guard's skip target, etc.) so the snapshot tracks
    // the original BasicBlock pointers in order, not just per-block
    // instructions ; restore drops any added blocks (their unique_ptrs
    // fall out of scope) and rebuilds func.blocks from the original order.
    //
    // Why a deep snapshot (not just per-block instrs) : the interpreter
    // has no CALL_R handler, so the lowering's expanded form (which
    // includes CALL_R for the destructor dispatch) MUST NOT survive past
    // JIT compile. Same pattern that protects the canonical IR for
    // pmod cache / re-JIT / dumpers.
    // Thread-local snapshot arena, reused across emitFunction calls on this
    // worker thread -- the emit analogue of the regalloc arena pool. The
    // pre-emit passes mutate `func` in place, so we deep-copy each block's
    // instructions/edges to restore afterward. Under parallel emit (Loop B),
    // 16 threads doing that through the global allocator inflate total emit
    // CPU ~4x (allocator + cache contention). reset() reclaims the prior function's copies
    // but retains the slab, so after warmup the deep-copy does zero heap
    // allocation and stays thread-local + contention-free.
    static thread_local BumpArena snapArena;
    snapArena.reset();
    static const bool ctStep = kCompileTimings.asBool();
    using SnapInstrVec = std::vector<Instruction, BumpAlloc<Instruction>>;
    using BlockPtrVec  = std::vector<BasicBlock*, BumpAlloc<BasicBlock*>>;
    struct BlockSnapshot {
        SnapInstrVec instructions;
        BlockPtrVec  successors;
        BlockPtrVec  predecessors;
        BlockSnapshot(SnapInstrVec i, BlockPtrVec s, BlockPtrVec p)
            : instructions(std::move(i)), successors(std::move(s)),
              predecessors(std::move(p)) {}
    };
    // NB: for a pointer Key, unordered_map's value_type is pair<Key const, V>
    // (const on the pointer), not pair<const Key-pointee, V> -- the allocator's
    // value_type must match exactly or MSVC's _ENFORCE_MATCHING_ALLOCATORS fires.
    using SnapAlloc = BumpAlloc<std::pair<BasicBlock* const, BlockSnapshot>>;
    std::vector<BasicBlock*, BumpAlloc<BasicBlock*>>
        originalOrder(BumpAlloc<BasicBlock*>{snapArena});
    std::unordered_map<BasicBlock*, BlockSnapshot, std::hash<BasicBlock*>,
                       std::equal_to<BasicBlock*>, SnapAlloc>
        savedByPtr(0, SnapAlloc{snapArena});
    savedByPtr.reserve(func.blocks.size());
    uint64_t _snapT = ctStep ? pcNowNs() : 0;
    {
        EMIT_TIME("snapshot");
        originalOrder.reserve(func.blocks.size());
        for (auto& b : func.blocks) {
            if (b) {
                originalOrder.push_back(b.get());
                // Arena-backed vectors ; move-constructed into the node (BumpAlloc
                // propagates on move, so the arena binding is preserved).
                savedByPtr.try_emplace(b.get(),
                    SnapInstrVec(b->instructions.begin(), b->instructions.end(), BumpAlloc<Instruction>{snapArena}),
                    BlockPtrVec(b->successors.begin(), b->successors.end(), BumpAlloc<BasicBlock*>{snapArena}),
                    BlockPtrVec(b->predecessors.begin(), b->predecessors.end(), BumpAlloc<BasicBlock*>{snapArena}));
            }
        }
    }
    if (ctStep) g_stepSnapNs += pcNowNs() - _snapT;

    // The JIT-only pre-emit passes (see cfg/transforms/emit_passes.h).
    // Order is locked :
    //   1. lowering must come first so subsequent passes see primitives
    //   2. cursor-indep rewrites produce 3-addr XOR_RR rd,rd,rd which
    //      step 3's 2-addr conversion must collapse
    //   3. 2-addr conversion + 4. slot normalization are independent
    //      (handle disjoint op sets) but both may insert MOVs / change
    //      instruction shapes
    // rel8/rel32 is decided after all of them, by the relaxation fixpoint
    // inside JitSelfEmitter::emit, because it integrates over every size
    // change they make (lowering can add ~50 bytes per DROP, cursor-indep
    // shrinks 4 per MOV-0, 2-addr can add a MOV per arith op).
    uint64_t _passT = ctStep ? pcNowNs() : 0;
    { EMIT_TIME("pass1_lowerRuntimeOps");    emitLowerRuntimeOps(func, emitCtx); }
    // The frame addresses LeaBaseFold left for this point: lowering has just made their
    // MEM_COPY / MEM_ZERO uses into moves it can rebase (FLAG_FOLD_AFTER_LOWERING). Those
    // were proved dead at the return already, so the return answer is not asked: true, the
    // conservative one.
    { EMIT_TIME("pass1b_leaBaseFold");       foldLeaBaseIntoMem(func, LeaFoldStage::AfterLowering, true); }
    { EMIT_TIME("pass2_cursorIndepRewrite"); emitCursorIndependentRewrites(func); }
    { EMIT_TIME("pass2b_elideLeafFrame");    emitElideLeafFrame(func); }
    { EMIT_TIME("pass3_2addrConvert");       emit2AddrConvert(func); }
    { EMIT_TIME("pass4_slotNormalize");      emitSlotNormalize(func); }
    if (ctStep) g_stepPassNs += pcNowNs() - _passT;

    // Emit-local scratch (reachability set, block index, label + FP-const maps)
    // allocates from the per-function arena instead of the global allocator.
    emitCtx.emitArena = &snapArena;
    JitSelfEmitResult selfRes;
    uint64_t _emitT = ctStep ? pcNowNs() : 0;
    { EMIT_TIME("emit_selfEmit"); PROFILE("JIT::selfEmit"); selfRes = JitSelfEmitter::emit(func, emitCtx); }
    if (ctStep) g_stepEmitNs += pcNowNs() - _emitT;
    // Restore the un-mutated IR for any future consumers.
    // 1. Move every unique_ptr from func.blocks into a temp map keyed by
    //    raw pointer (so we can look up which were originals).
    // 2. Rebuild func.blocks from originalOrder, restoring instructions.
    // 3. Anything left in the temp map = blocks ADDED by lowering ; their
    //    unique_ptrs are destroyed when the map falls out of scope.
    {
        EMIT_TIME("restore");
        using OwnedAlloc = BumpAlloc<std::pair<BasicBlock* const, std::unique_ptr<BasicBlock>>>;
        std::unordered_map<BasicBlock*, std::unique_ptr<BasicBlock>, std::hash<BasicBlock*>,
                           std::equal_to<BasicBlock*>, OwnedAlloc>
            owned(0, OwnedAlloc{snapArena});
        owned.reserve(func.blocks.size());
        for (auto& uptr : func.blocks) {
            if (uptr) owned[uptr.get()] = std::move(uptr);
        }
        func.blocks.clear();
        func.blocks.reserve(originalOrder.size());
        for (BasicBlock* origPtr : originalOrder) {
            auto it = owned.find(origPtr);
            if (it == owned.end()) continue;   // defensive
            auto snapIt = savedByPtr.find(origPtr);
            if (snapIt == savedByPtr.end()) continue;   // defensive
            BlockSnapshot& snap = snapIt->second;
            // Copy-assign (not move) : snapshot vectors are arena-backed pmr,
            // the block's are std::vector. assign reuses the block's existing
            // capacity (the passes only grew it), so this is a memcpy, no realloc.
            it->second->instructions.assign(snap.instructions.begin(), snap.instructions.end());
            it->second->successors.assign(snap.successors.begin(), snap.successors.end());
            it->second->predecessors.assign(snap.predecessors.begin(), snap.predecessors.end());
            func.blocks.push_back(std::move(it->second));
        }
    }
    return selfRes;
}

void* JitCompiler::placeEmitted(Function& func, JitSelfEmitResult& selfRes,
                                const JitEmitContext& emitCtx) {
    if (selfRes.ok) {
        EMIT_TIME("allocate_patch");
        size_t codeSize = selfRes.bytes.size();
        const void* rawCode = selfRes.bytes.data();
        void* cachedCode = codeCache().allocate(codeSize, layoutKeyOf(func));
        if (!cachedCode) return nullptr;
        std::memcpy(cachedCode, rawCode, codeSize);
        // The JIT's link step: every address the placed copy holds, from the fixups.
        applyJitFixups(static_cast<uint8_t*>(cachedCode), selfRes.fixups, emitCtx);
        // Pass 4's sites: each direct callee to bind, and each indirect CALL sequence it may
        // rewrite to `call rel32`. Offsets are relative to the function's code start.
        {
            // One lock per function (not per site). compileAll places serially; the lock
            // keeps placeEmitted safe for any caller that does not.
            std::lock_guard<std::mutex> pdcLock(pendingDirectCallsMutex_);
            for (const Fixup& f : selfRes.fixups) {
                uint8_t* site = static_cast<uint8_t*>(cachedCode) + f.site;
                if (const RelocCallee* c = std::get_if<RelocCallee>(&f.target))
                    pendingDirectCalls_.push_back({site, c->funcId, true, &func});
                else if (const OpndTableEntry* e = std::get_if<OpndTableEntry>(&f.target);
                         e && e->callSite)
                    pendingDirectCalls_.push_back({site, e->funcId, false, &func});
            }
        }
        if (captureCodeDump_) {
            std::lock_guard<std::mutex> lk(placedMutex_);
            PlacedCode& pc = placed_[&func];
            pc.listing = std::move(selfRes.listing);
            pc.marks = std::move(selfRes.listingMarks);
            pc.fixups = selfRes.fixups;
        }
        JIT_DEBUG_PRINT("self-emit %s : %zu bytes at %p\n",
                        func.name.c_str(), codeSize, cachedCode);
        registerJitFunc(targetImage().symbols, cachedCode, codeSize, func.name.c_str(), func,
                        codeCache().inArena(cachedCode) ? codeCache().arenaBase() : nullptr);
        return cachedCode;
    }
    // isEligible() consults JitSelfEmitter::canEmit for every op, so a bail
    // here means canEmit and emit() disagree (e.g. a DISPATCH op with a
    // missing EncRow) -- an internal invariant violation, not an expected
    // path. Surface it loudly.
    std::fprintf(stderr,
        "[self-emit] FATAL : '%s' passed isEligible() but emit() bailed: %s\n",
        func.name.c_str(), selfRes.bailReason.c_str());
    std::abort();
}

// ============================================================================
// Pass 4 : indirect → direct call patching
// ============================================================================
//
// Each entry in pendingDirectCalls_ marks a 16-byte indirect CALL sequence
// in already-placed JIT code:
//     49 BA <imm64>   mov r10, &table[id]   (10 bytes)
//     4D 8B 12        mov r10, [r10]        (3 bytes)
//     41 FF D2        call r10              (3 bytes)
// Once the dispatch table is final (after compileAll's setEntry passes), the
// callee's absolute code address is known. If it lands within ±2 GB of the
// call site we overwrite the 16 bytes with
//     E8 <rel32>      call target           (5 bytes)
//     <11-byte NOP>                          (padding to preserve the 16-byte
//                                            footprint so nothing downstream
//                                            shifts)
// The `call rel32` is placed FIRST so its return address is site+5; the 11
// inert NOP bytes that follow execute once after return — a single multi-byte
// NOP keeps that to one decoded uop on hot recursive paths.
//
// Correctness rests on every recorded target being FINAL for this instance:
// setEntry is called only from compileAll (Pass 2 JIT code, Pass 3
// trampolines) and never replaced afterward, so by the time this runs no
// entry will move. Out-of-range targets (typically intrinsics/externs living
// in the host image >2 GB from the code cache) stay indirect.
int JitCompiler::patchDirectCalls() {
    // no-direct-call stops the upgrade of indirect sites below, not the stamping of direct
    // ones: a site emitted direct (an #asm block's `CALL name` is, whatever the flag) has no
    // indirect fallback, and unstamped it calls the instruction after it.
    static const bool noUpgrade = kNoDirectCall.asBool();

    int patchedCount = 0;
    for (const auto& pc : pendingDirectCalls_) {
        void* target = functionTable().getEntry(pc.calleeFuncId);

        auto* site = static_cast<uint8_t*>(pc.site);

        // ---- direct-call site : the bytes are already `E8 <placeholder>`. -----
        // Stamp only the rel32 (= target - (site+5)); no overwrite, no NOP.
        // A Direct site is, by construction, an in-module function that got a
        // final JIT setEntry this compileAll and lives in the (<<2 GB) code
        // cache -- so a missing entry or out-of-range target is an invariant
        // violation (the 5-byte slot has no fallback), not a stay-indirect.
        if (pc.direct) {
            if (!target) {
                throw std::runtime_error(
                    "patchDirectCalls : direct call site has no final entry "
                    "for funcId " + std::to_string(pc.calleeFuncId)
                    + " (eligible target failed to compile?)");
            }
            int64_t rel = reinterpret_cast<int64_t>(target)
                        - (reinterpret_cast<int64_t>(site) + 5);
            if (rel < INT32_MIN || rel > INT32_MAX) {
                throw std::runtime_error(
                    "patchDirectCalls : direct-call rel32 out of range for funcId "
                    + std::to_string(pc.calleeFuncId)
                    + " (in-module code cache should be << 2 GB)");
            }
            int32_t rel32 = static_cast<int32_t>(rel);
            std::memcpy(site + 1, &rel32, 4);   // site[0] is the E8 opcode
            ++patchedCount;
            continue;
        }

        // ---- Legacy indirect site : overwrite 16 bytes when in range. ------
        if (noUpgrade) continue;
        if (!target) continue;                 // no final entry -> stay indirect

        // rel32 is measured from the end of the 5-byte `call` (site + 5).
        int64_t rel = reinterpret_cast<int64_t>(target)
                    - (reinterpret_cast<int64_t>(site) + 5);
        if (rel < INT32_MIN || rel > INT32_MAX) continue;   // out of rel32 range

        int32_t rel32 = static_cast<int32_t>(rel);
        uint8_t patch[16];
        patch[0] = 0xE8;                       // call rel32
        std::memcpy(patch + 1, &rel32, 4);
        // 11 bytes of NOP padding to preserve the 16-byte footprint, as two
        // canonical multi-byte NOPs (8 + 3) — no redundant prefixes, two
        // clean uops executed once per call after the direct call returns:
        //   0F 1F 84 00 00 00 00 00   nop  dword [rax+rax*1+0x0]   (8)
        //   0F 1F 00                  nop  dword [rax]             (3)
        static const uint8_t nop11[11] = {
            0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x0F, 0x1F, 0x00
        };
        std::memcpy(patch + 5, nop11, 11);
        std::memcpy(site, patch, 16);
        ++patchedCount;
        if (captureCodeDump_) {
            const auto* start = static_cast<const uint8_t*>(pc.caller->nativeCode);
            placed_[pc.caller].patchedIndirect.push_back(
                {static_cast<uint32_t>(site - start), pc.calleeFuncId});
        }
    }
    return patchedCount;
}

std::string JitCompiler::renderCodeDump(const IR& ir, bool asmListing, bool includeImported) const {
    auto calleeName = [&](uint32_t funcId) -> std::string {
        const CallableInfo* ci = ir.callables.getByFuncId(funcId);
        return ci ? std::string(ci->mangledName.c_str()) : "funcId " + std::to_string(funcId);
    };
    std::string out;
    char buf[160];
    for (const auto& fp : ir.functions) {
        const Function* func = fp.get();
        if (!func || (func->imported && !includeImported)) continue;
        out += "; ===== ";
        out += func->name.c_str();
        out += " =====\n";
        auto it = placed_.find(func);
        if (!func->nativeCode || it == placed_.end()) {
            out += "; (no native code: runs in the interpreter)\n\n";
            continue;
        }
        const PlacedCode& pc = it->second;
        const size_t n = image_->symbols.codeSize(func->nativeCode);
        if (n == 0)
            throw std::runtime_error(std::string("code dump: no symbol for placed function ") +
                                     func->name.c_str());
        if (asmListing) {
            // With dump-code-offsets, each line carries its offset in the function and its
            // address mod 64 -- where it sits in a cache line, which is what an alignment
            // question turns on, and what no listing without addresses can answer. Off by
            // default: the bench tools compare listings line by line (ab.phorm's asm mode
            // decides which kernels changed that way), and an offset differs on every line
            // after any change in size.
            static const bool offsets = kDumpCodeOffsets.asBool();
            const uintptr_t base = reinterpret_cast<uintptr_t>(func->nativeCode);
            if (offsets) {
                snprintf(buf, sizeof(buf), "; base 0x%llx (mod 64 = %u), %zu bytes\n",
                         static_cast<unsigned long long>(base), static_cast<unsigned>(base % 64), n);
                out += buf;
            }
            // The tag TRAILS the line as a comment; a label line carries none, and the
            // instruction after it has the same address.
            FlatMap<size_t, uint32_t> offsetAt;
            for (const auto& mk : pc.marks)
                if (!mk.label) offsetAt.emplace(mk.textPos, mk.byteOffset);
            auto lineTag = [&](uint32_t off, bool hasComment) {
                if (!offsets) return std::string();
                snprintf(buf, sizeof(buf), "%s+%04x @%u", hasComment ? "  " : "  ; ", off,
                         static_cast<unsigned>((base + off) % 64));
                return std::string(buf);
            };
            // pc.listing[from, to), each instruction line ended by its tag.
            auto appendTagged = [&](std::string& dst, size_t from, size_t to) {
                while (from < to) {
                    size_t eol = pc.listing.find('\n', from);
                    size_t end = (eol == std::string::npos || eol >= to) ? to : eol;
                    dst.append(pc.listing, from, end - from);
                    auto at = offsetAt.find(from);
                    if (at != offsetAt.end()) {
                        const bool hasComment =
                            pc.listing.find(';', from) < end;
                        dst += lineTag(at->second, hasComment);
                    }
                    if (end < to) dst += '\n';
                    from = end < to ? end + 1 : to;
                }
            };
            // Pass 4 rewrote these 16-byte indirect sequences after the listing was rendered:
            // replace each one's lines with what the bytes now hold.
            std::string text;
            size_t from = 0;
            std::vector<std::pair<uint32_t, uint32_t>> patched = pc.patchedIndirect;
            std::sort(patched.begin(), patched.end());
            for (const auto& [site, callee] : patched) {
                size_t first = SIZE_MAX, last = pc.listing.size();
                for (size_t m = 0; m < pc.marks.size(); ++m) {
                    const auto& mk = pc.marks[m];
                    if (first == SIZE_MAX) {
                        if (!mk.label && mk.byteOffset == site) first = mk.textPos;
                    } else if (mk.byteOffset >= site + 16) {
                        last = mk.textPos;
                        break;
                    }
                }
                if (first == SIZE_MAX || first < from)
                    throw std::runtime_error(std::string("code dump: no listing line at patched call +") +
                                             std::to_string(site) + " in " + func->name.c_str());
                appendTagged(text, from, first);
                text += "  call rel32  ; ";
                text += callNoteText(callee, &ir.callables);
                text += "  (Pass 4: was the indirect table call)";
                text += lineTag(site, true);
                text += "\n  nop x11  ; Pass 4 fill";
                text += lineTag(site + 5, true);
                text += "\n";
                from = last;
            }
            appendTagged(text, from, pc.listing.size());
            out += text;
            out += "\n";
            continue;
        }
        std::snprintf(buf, sizeof(buf), "; bytes=%zu\n", n);
        out += buf;
        const auto* d = static_cast<const uint8_t*>(func->nativeCode);
        for (size_t i = 0; i < n; ++i) {
            if (i % 16 == 0) { std::snprintf(buf, sizeof(buf), "%04zX  ", i); out += buf; }
            std::snprintf(buf, sizeof(buf), "%02X ", d[i]);
            out += buf;
            if (i % 16 == 15) out += "\n";
        }
        if (n % 16 != 0) out += "\n";
        // The fields whose value is where something landed rather than what the code is.
        std::vector<std::pair<uint32_t, std::string>> relocs;
        auto overwrittenByPass4 = [&](uint32_t off) {
            for (const auto& p : pc.patchedIndirect)
                if (off >= p.first && off < p.first + 16) return true;
            return false;
        };
        for (const Fixup& f : pc.fixups) {
            if (overwrittenByPass4(f.field)) continue;
            // A direct callee by its name alone: the funcId differs between processes.
            if (const RelocCallee* c = std::get_if<RelocCallee>(&f.target))
                std::snprintf(buf, sizeof(buf), "; reloc +0x%x rel32 %s\n", f.field,
                              calleeName(c->funcId).c_str());
            else
                std::snprintf(buf, sizeof(buf), "; reloc +0x%x abs%u %s\n", f.field,
                              (unsigned)f.width * 8, fixupTargetText(f.target, &ir.callables).c_str());
            relocs.push_back({f.field, buf});
        }
        for (const auto& [site, callee] : pc.patchedIndirect) {
            std::snprintf(buf, sizeof(buf), "; reloc +0x%x rel32 %s (Pass 4)\n", site + 1,
                          calleeName(callee).c_str());
            relocs.push_back({site + 1, buf});
        }
        std::sort(relocs.begin(), relocs.end());
        for (const auto& r : relocs) out += r.second;
        out += "\n";
    }
    return out;
}

// ============================================================================
// JIT→Interpreter Bridge
// ============================================================================
//
// Called by per-function self-emitted trampolines when JIT code calls a function that
// wasn't JIT-compiled. Bridges from native x64 calling convention back into
// the interpreter.

// `regSpill` is the trampoline's spill of the incoming register args, laid out
// as NUM_PARAM_REGS integer slots followed by NUM_XMM_PARAM_REGS floating-point
// slots. `stackArgs` points at the caller's overflow area -- arg
// NUM_PARAM_REGS + k sits at stackArgs[k].
//
// Taking POINTERS rather than a fixed a0..a3 is what makes this arity-general:
// with exactly four integers, a callee with more parameters would lose the rest
// and one with a floating-point parameter would get the wrong register's
// contents. A C callback arrives through here with whatever signature it likes.
extern "C" int64_t jit_interp_bridge(Interpreter* interp, Function* func,
                                      const int64_t* regSpill,
                                      const int64_t* stackArgs) {
    JIT_DEBUG_PRINT("BRIDGE interp=%p func=%p '%s' params=%zu\n",
            (void*)interp, (void*)func, func ? func->name.c_str() : "NULL",
            func ? func->params.size() : 0);
    // Each calling thread (main + every spawned worker) gets its own
    // ExecutionContext. Sharing interp->getMainContext() would let JIT
    // workers stomp main's CPU state, stack, and pc while main is
    // concurrently running its own JIT code (test_parallel_races.cpp
    // exercises this at -O2 under PHORM_RACE_PERTURB). Mirrors the actor
    // runtime's per-worker t_workerCtx pattern.
    //
    // thread_local is lazily constructed on first use per thread, and
    // the lambda-initializer calls initializeStack() exactly once —
    // subsequent calls on the same thread skip straight to the
    // callFunctionOnContext invocation. Threads that never cross into
    // the interpreter never pay the 1MB CallStack allocation.
    thread_local ExecutionContext t_bridgeCtx = []() {
        ExecutionContext c;
        c.initializeStack();
        return c;
    }();
    // Rebuild the argument list from the callee's OWN signature -- the only
    // thing that says how many arguments there are and which bank each
    // travelled in. A native caller cannot tell us; it just followed the ABI.
    const size_t nparams = func ? func->params.size() : 0;
    std::vector<int64_t> args;
    args.reserve(nparams);
    const TypeRegistry& types = interp->getProgram().types;
    for (size_t i = 0; i < nparams; ++i) {
        const ParamSlot s = classifyParamSlot(func->params, i, types);
        if (!s.inRegister) {
            args.push_back(stackArgs[s.stackIndex]);
        } else if (s.isFp) {
            // The spill is NUM_PARAM_REGS integer slots followed by the FP ones.
            args.push_back(regSpill[x64::NUM_PARAM_REGS + s.regIndex]);
        } else {
            args.push_back(regSpill[s.regIndex]);
        }
    }
    return interp->callFunctionOnContext(t_bridgeCtx, func, std::move(args));
}

bool JitCompiler::buildTrampolineTemplate() {
    if (trampolineTemplate_) return true;  // Already built
    if (!interp_) return false;

    // Self-emit the trampoline directly via the encoder dispatcher -- no FASM.
    // It spills every parameter register to its frame and calls
    // `jit_interp_bridge(interp, func, &regSpill, &stackArgs)`, so any arity
    // and any mix of integer and FP args reaches the interpreter. The
    // `mov <reg>, SENTINEL` for the Function* is emitted with its imm64 byte
    // offset recorded for per-trampoline patching at generateTrampoline time.
    //
    // The sequence is the same on both ABIs -- the incoming args and the
    // bridge's four are both PARAM_REG / XMM_PARAM_REG in order -- so only the
    // frame layout below is per-ABI.
    static constexpr uint64_t SENTINEL = 0xDEADBEEFDEADBEEFULL;
    MachBuffer mb;
    VReg vRSP = physGpr(x64::RSP);
    VReg vR10 = physGpr(x64::R10);
    auto paramReg = [](size_t i) { return physGpr(x64::PARAM_REG[i]); };

#ifdef _WIN32
    // Frame: [0,32) shadow for the bridge call, [32,64) the four integer param
    // regs, [64,96) the four XMM param regs, [96,104) padding. 104 keeps RSP
    // 16-aligned at the call (entry RSP is 8 mod 16 after the caller's CALL).
    // Incoming overflow args stay where the caller put them, at entry_rsp+40,
    // which is rsp+144 once the frame is down -- the bridge indexes them there
    // rather than this stub copying a count it does not know.
    constexpr int32_t kGprSpill = 32;
    constexpr int32_t kXmmSpill = 64;
    constexpr int32_t kStackArgsFromRsp = 104 + 8 + 32;   // frame + retaddr + shadow
    constexpr int32_t frameBytes = 104;
#else
    // SysV: six integer param regs and eight XMM, no shadow space.
    // Frame: [0,48) the six integer regs, [48,112) the eight XMM regs,
    // [112,120) padding to keep RSP 16-aligned at the call. Overflow args sit
    // at entry_rsp+8, i.e. rsp+128 once the frame is down.
    constexpr int32_t kGprSpill = 0;
    constexpr int32_t kXmmSpill = 48;
    constexpr int32_t kStackArgsFromRsp = 120 + 8;   // frame + return address
    constexpr int32_t frameBytes = 120;
#endif
    bool ok = emit_synth(Op::SUB_RI, vRSP, vRSP, NO_REG, frameBytes, 0, 8, mb);
    // Spill the param regs BEFORE anything clobbers them. A callee taking a
    // double reads XMM, so forwarding only the GPRs would hand it an unrelated
    // value.
    for (size_t i = 0; ok && i < x64::NUM_PARAM_REGS; ++i)
        ok = emitIR(Instr::mov_mr(vRSP, kGprSpill + static_cast<int32_t>(8 * i),
                                  paramReg(i), /*size=*/8), mb);
    for (size_t i = 0; ok && i < x64::NUM_XMM_PARAM_REGS; ++i)
        ok = emitIR(Instr::movsd_mr(vRSP, kXmmSpill + static_cast<int32_t>(8 * i),
                                    physVec(x64::XMM_PARAM_REG[i])), mb);
    // bridge arg2 = &regSpill, arg3 = &stackArgs. Built with MOV+ADD rather
    // than LEA so this stays on instruction forms the stub already uses.
    ok = ok
        && emitIR(Instr::mov_rr(paramReg(2), vRSP), mb)
        && emit_synth(Op::ADD_RI, paramReg(2), paramReg(2), NO_REG, kGprSpill, 0, 8, mb)
        && emitIR(Instr::mov_rr(paramReg(3), vRSP), mb)
        && emit_synth(Op::ADD_RI, paramReg(3), paramReg(3), NO_REG, kStackArgsFromRsp, 0, 8, mb)
        && emitIR(Instr::mov_ri(paramReg(0),                         // interp -> arg0
                                static_cast<int64_t>(reinterpret_cast<uintptr_t>(interp_))),
                  mb);
    if (!ok) {
        JIT_DEBUG_PRINT("Trampoline self-emit failed (prologue/spill/mov_ri interp)\n");
        return false;
    }
    // Sentinel (Function*) rides in bridge arg1. mov_ri is REX.W + B8+r + imm64
    // for RDX and RSI alike, so the imm64 is the last 8 bytes.
    if (!emitIR(Instr::mov_ri(paramReg(1), static_cast<int64_t>(SENTINEL)), mb)) {
        JIT_DEBUG_PRINT("Trampoline self-emit failed (mov_ri func)\n");
        return false;
    }
    const size_t patchOffset = mb.size() - 8;

    if (!emitIR(Instr::mov_ri(vR10,
                            static_cast<int64_t>(
                                reinterpret_cast<uintptr_t>(&jit_interp_bridge))),
                    mb)
        || !emitIR(Instr::call_r(vR10), mb)
        || !emit_synth(Op::ADD_RI, vRSP, vRSP, NO_REG, frameBytes, 0, 8, mb)
        || !emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb))
    {
        JIT_DEBUG_PRINT("Trampoline self-emit failed (epilogue)\n");
        return false;
    }

    // Sanity check : confirm the sentinel actually sits at patchOffset.
    // If this trips it's an EncRow change that altered MOV_RI imm64
    // layout (we'd want to know immediately, not discover it as silent
    // bad trampoline patching at runtime).
    {
        uint64_t observed = 0;
        std::memcpy(&observed, mb.data() + patchOffset, 8);
        if (observed != SENTINEL) {
            JIT_DEBUG_PRINT("Trampoline sentinel placement check failed : "
                            "expected at offset %zu\n", patchOffset);
            return false;
        }
    }

    size_t codeSize = mb.size();
    void* cachedTemplate = codeCache().allocate(codeSize, 0);
    if (!cachedTemplate) return false;
    std::memcpy(cachedTemplate, mb.data(), codeSize);

    trampolineTemplate_ = cachedTemplate;
    trampolineTemplateSize_ = codeSize;
    trampolinePatchOffset_ = patchOffset;

    JIT_DEBUG_PRINT("Trampoline template (self-emit): %zu bytes at %p, patch offset=%zu\n",
                    codeSize, cachedTemplate, patchOffset);
    return true;
}

void* JitCompiler::generateTrampoline(Function& func) {
    if (!interp_) return nullptr;

    // Build template on first call (one FASM invocation)
    if (!buildTrampolineTemplate()) return nullptr;

    // Stamp out a copy and patch the Function* pointer
    void* code = codeCache().allocate(trampolineTemplateSize_, layoutKeyOf(func) + 1);
    if (!code) return nullptr;

    std::memcpy(code, trampolineTemplate_, trampolineTemplateSize_);

    // Patch sentinel with real Function* address
    uint64_t funcAddr = reinterpret_cast<uint64_t>(&func);
    std::memcpy(static_cast<char*>(code) + trampolinePatchOffset_, &funcAddr, 8);

    JIT_DEBUG_PRINT("Trampoline %s: %zu bytes at %p\n",
                    func.name.c_str(), trampolineTemplateSize_, code);
    return code;
}

// ============================================================================
// Marshal Stub — interpreter→JIT bridge for mixed GPR/XMM args
// ============================================================================
//
// Signature: int64_t marshal(MarshalCtx* ctx)
// Windows x64: RCX = ctx
//
// Reads register args, overflow args, xmmMask, fpReturn from the context.
// Pushes overflow args onto the real stack, distributes register args to
// GPR/XMM based on xmmMask, calls fn. If fpReturn, moves XMM0 to RAX.

// Branch-to-label helper (emit_jcc_label), logging a missing row.
bool marshalJccTo(MachBuffer& mb, Op jccOp, LabelId lbl) {
    if (!emit_jcc_label(jccOp, lbl, mb)) {
        JIT_DEBUG_PRINT("Marshal stub : JCC missing EncRow\n");
        return false;
    }
    return true;
}

// Pad RSP for the call, then push the overflow args right-to-left. The count
// is the dword at [ctx+countDisp], the array pointer the qword at
// [ctx+argsDisp]. The caller's prologue leaves RSP 8 (mod 16) and each push
// shifts it by 8, so an EVEN count takes the pad. Clobbers RAX, RCX, RSI.
//   mov ecx,[ctx+countDisp]; test ecx,1; jnz .aligned; sub rsp,8; .aligned:
//   mov ecx,[ctx+countDisp]; test ecx,ecx; jz .noov
//   mov rsi,[ctx+argsDisp]; lea rax,[rsi+rcx*8-8]
//   .pushloop: push [rax]; sub rax,8; dec ecx; jnz .pushloop; .noov:
bool marshalEmitOverflowPush(MachBuffer& mb, VReg ctx, int32_t countDisp, int32_t argsDisp) {
    using x64::RAX;  using x64::RCX;  using x64::RSP;  using x64::RSI;
    LabelId lblAligned    = mb.label();
    LabelId lblNoOverflow = mb.label();
    LabelId lblPushLoop   = mb.label();
    emit_synth(Op::MOV_RM, physGpr(RCX), ctx, NO_REG, 0, countDisp, 4, mb);
    emit_synth(Op::TEST_RI, physGpr(RCX), NO_REG, NO_REG, 1, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JNE, lblAligned)) return false;
    emit_synth(Op::SUB_RI, physGpr(RSP), NO_REG, NO_REG, 8, 0, 8, mb);
    mb.bind(lblAligned);

    emit_synth(Op::MOV_RM, physGpr(RCX), ctx, NO_REG, 0, countDisp, 4, mb);
    emit_synth(Op::TEST_RR, physGpr(RCX),
               physGpr(RCX), NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblNoOverflow)) return false;
    emit_synth(Op::MOV_RM, physGpr(RSI), ctx, NO_REG, 0, argsDisp, 8, mb);
    EncoderInstruction lea{};   // SIB: base=rsi, idx=rcx, scale=8
    lea.op    = Op::LEA_R;
    lea.rd    = physGpr(RAX);
    lea.rs1   = physGpr(RSI);
    lea.rs2   = physGpr(RCX);
    lea.scale = 8;
    lea.disp  = -8;
    lea.size  = 8;
    emit_instr(lea, mb);
    mb.bind(lblPushLoop);
    emit_synth(Op::PUSH_M, physGpr(RAX), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::SUB_RI, physGpr(RAX), NO_REG, NO_REG, 8, 0, 8, mb);
    emit_synth(Op::DEC_R, physGpr(RCX), NO_REG, NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JNE, lblPushLoop)) return false;
    mb.bind(lblNoOverflow);
    return true;
}

// After the call: the C caller reads one int64_t, so when the fpReturn flag (tested in
// `flagReg`) is set the XMM0 result moves to RAX -- `test f, f ; jz .retdone ; movq rax,
// xmm0 ; .retdone:` -- then the frame comes down: mov rsp, rbp collapses the overflow
// args, the alignment pad and the shadow space in one move. The pops are the ABI's.
bool marshalFpReturnAndUnwind(MachBuffer& mb, VReg flagReg) {
    using x64::RAX;  using x64::RSP;  using x64::RBP;
    LabelId lblRetDone = mb.label();
    emit_synth(Op::TEST_RR, flagReg, flagReg, NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblRetDone)) return false;
    emit_synth(Op::MOVQ_RX, physGpr(RAX),
               physVec(0) /*xmm0*/, NO_REG, 0, 0, 8, mb);
    mb.bind(lblRetDone);
    emit_synth(Op::MOV_RR, physGpr(RSP),
               physGpr(RBP), NO_REG, 0, 0, 8, mb);
    return true;
}

#ifdef _WIN32
// Distribute args based on xmmMask + isVariadic (Win64): the four register
// args sit in R10/R11/RAX/R8, xmmMask in CL, isVariadic in EDX, ctx in RDI.
bool marshalWin64Distribute(MachBuffer& mb) {
    using x64::RAX;  using x64::RCX;  using x64::RDX;
    using x64::RDI;
    using x64::R8;   using x64::R9;   using x64::R10;  using x64::R11;
    LabelId lblA3Gpr       = mb.label();
    LabelId lblA3d         = mb.label();
    LabelId lblA2Gpr       = mb.label();
    LabelId lblA2d         = mb.label();
    LabelId lblA1Gpr       = mb.label();
    LabelId lblA1d         = mb.label();
    LabelId lblA0Gpr       = mb.label();
    LabelId lblA0d         = mb.label();

    // ---- Distribute args based on xmmMask + isVariadic --------------
    // For each arg slot i :
    //   xmmMask bit i clear            : GPR only (mov GPR_i, src)
    //   xmmMask bit i set, !isVariadic : XMM only (movq XMM_i, src)
    //   xmmMask bit i set, isVariadic  : BOTH GPR and XMM (variadic
    //                                     mirrors FP into the GPR slot)
    //
    // Done HIGH to LOW so each step's `src` is still in its scratch
    // (a1 / a0 distribute LAST, after which r11 / r10 are released).
    //
    // arg3 : R8 -> R9 or XMM3 (or both)
    //   test cl, 8 ; jz .a3_gpr ; movq xmm3, r8 ; test edx, edx ; jz .a3d
    //   .a3_gpr: mov r9, r8 ; .a3d:
    emit_synth(Op::TEST_RI, physGpr(RCX), NO_REG, NO_REG, 8, 0, 1, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA3Gpr)) return false;
    emit_synth(Op::MOVQ_XR, physVec(3) /*xmm3*/,
               physGpr(R8), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::TEST_RR, physGpr(RDX),
               physGpr(RDX), NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA3d)) return false;
    mb.bind(lblA3Gpr);
    emit_synth(Op::MOV_RR, physGpr(R9),
               physGpr(R8), NO_REG, 0, 0, 8, mb);
    mb.bind(lblA3d);

    // arg2 : RAX -> R8 or XMM2 (or both)
    emit_synth(Op::TEST_RI, physGpr(RCX), NO_REG, NO_REG, 4, 0, 1, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA2Gpr)) return false;
    emit_synth(Op::MOVQ_XR, physVec(2) /*xmm2*/,
               physGpr(RAX), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::TEST_RR, physGpr(RDX),
               physGpr(RDX), NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA2d)) return false;
    mb.bind(lblA2Gpr);
    emit_synth(Op::MOV_RR, physGpr(R8),
               physGpr(RAX), NO_REG, 0, 0, 8, mb);
    mb.bind(lblA2d);

    // arg1 : R11 -> RDX or XMM1 (or both). The GPR-arm clobbers RDX
    // (which still holds isVariadic) ; that is safe only because edx is
    // not read again -- arg0 re-reads isVariadic from [rdi+60] for its
    // own variadic check.
    emit_synth(Op::TEST_RI, physGpr(RCX), NO_REG, NO_REG, 2, 0, 1, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA1Gpr)) return false;
    emit_synth(Op::MOVQ_XR, physVec(1) /*xmm1*/,
               physGpr(R11), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::TEST_RR, physGpr(RDX),
               physGpr(RDX), NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA1d)) return false;
    mb.bind(lblA1Gpr);
    emit_synth(Op::MOV_RR, physGpr(RDX),
               physGpr(R11), NO_REG, 0, 0, 8, mb);
    mb.bind(lblA1d);

    // arg0 : R10 -> RCX or XMM0 (or both). xmmMask is tested BEFORE the
    // GPR mov clobbers CL ; RCX is not touched until the GPR arm. For the
    // variadic check we re-read [rdi+60] into R11 (now free -- arg1
    // distribution consumed it) since RDX was potentially clobbered by
    // the arg1 GPR-arm.
    emit_synth(Op::TEST_RI, physGpr(RCX), NO_REG, NO_REG, 1, 0, 1, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA0Gpr)) return false;
    emit_synth(Op::MOVQ_XR, physVec(0) /*xmm0*/,
               physGpr(R10), NO_REG, 0, 0, 8, mb);
    // Re-read isVariadic from ctx into R11 (RDX is potentially
    // clobbered, but RDI still points at the ctx).
    emit_synth(Op::MOV_RM, physGpr(R11),
               physGpr(RDI), NO_REG, 0, 60, 4, mb);
    emit_synth(Op::TEST_RR, physGpr(R11),
               physGpr(R11), NO_REG, 0, 0, 4, mb);
    if (!marshalJccTo(mb, Op::X86_JE, lblA0d)) return false;
    mb.bind(lblA0Gpr);
    emit_synth(Op::MOV_RR, physGpr(RCX),
               physGpr(R10), NO_REG, 0, 0, 8, mb);
    mb.bind(lblA0d);
    return true;
}

// Win64 stub body: prologue, overflow push, shadow space, register loads,
// distribution, call, fpReturn + epilogue.
bool marshalWin64Body(MachBuffer& mb) {
    using x64::RAX;  using x64::RCX;  using x64::RDX;  using x64::RBX;
    using x64::RSP;  using x64::RBP;  using x64::RSI;  using x64::RDI;
    using x64::R8;   using x64::R10;  using x64::R11;

    // ---- Callee-saved prologue (Win64 sets : RBP RBX RSI RDI) -------
    emit_synth(Op::PUSH_R, physGpr(RBP), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::PUSH_R, physGpr(RBX), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::PUSH_R, physGpr(RSI), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::PUSH_R, physGpr(RDI), NO_REG, NO_REG, 0, 0, 8, mb);
    // mov rbp, rsp -- frame pointer (after the four pushes ; epilogue
    // restores rsp from rbp in one move).
    emit_synth(Op::MOV_RR, physGpr(RBP),
               physGpr(RSP), NO_REG, 0, 0, 8, mb);

    // ---- RDI = MarshalCtx* (was passed in RCX) ----------------------
    emit_synth(Op::MOV_RR, physGpr(RDI),
               physGpr(RCX), NO_REG, 0, 0, 8, mb);

    // ---- Alignment pad + overflow args (numOverflow +56, overflowArgs +48) --
    // The four callee-saved pushes leave RSP 8 (mod 16).
    if (!marshalEmitOverflowPush(mb, physGpr(RDI), 56, 48)) return false;

    // ---- Shadow space (Win64 ABI : 32 bytes before the call) --------
    emit_synth(Op::SUB_RI, physGpr(RSP), NO_REG, NO_REG, 32, 0, 8, mb);

    // ---- Load fn pointer, masks, register args ----------------------
    //   mov rbx, [rdi]       ; fn
    //   mov ecx, [rdi+40]    ; xmmMask (cl)
    //   mov esi, [rdi+44]    ; fpReturn
    //   mov r10, [rdi+8]     ; regArgs[0]
    //   mov r11, [rdi+16]    ; regArgs[1]
    //   mov rax, [rdi+24]    ; regArgs[2]
    //   mov r8,  [rdi+32]    ; regArgs[3]
    //   mov edx, [rdi+60]    ; isVariadic
    emit_synth(Op::MOV_RM, physGpr(RBX),
               physGpr(RDI), NO_REG, 0, 0,  8, mb);
    emit_synth(Op::MOV_RM, physGpr(RCX),
               physGpr(RDI), NO_REG, 0, 40, 4, mb);
    emit_synth(Op::MOV_RM, physGpr(RSI),
               physGpr(RDI), NO_REG, 0, 44, 4, mb);
    emit_synth(Op::MOV_RM, physGpr(R10),
               physGpr(RDI), NO_REG, 0, 8,  8, mb);
    emit_synth(Op::MOV_RM, physGpr(R11),
               physGpr(RDI), NO_REG, 0, 16, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(RAX),
               physGpr(RDI), NO_REG, 0, 24, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(R8),
               physGpr(RDI), NO_REG, 0, 32, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(RDX),
               physGpr(RDI), NO_REG, 0, 60, 4, mb);

    if (!marshalWin64Distribute(mb)) return false;

    // ---- Call the target function -----------------------------------
    // CALL_R is `call rd` (FF /2) -- target lives in rd, not rs1.
    emit_synth(Op::CALL_R, physGpr(RBX), NO_REG, NO_REG, 0, 0, 8, mb);

    // ---- If fpReturn (in ESI), move the XMM0 result to RAX; epilogue ----
    if (!marshalFpReturnAndUnwind(mb, physGpr(RSI))) return false;
    emit_synth(Op::POP_R, physGpr(RDI), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::POP_R, physGpr(RSI), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::POP_R, physGpr(RBX), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::POP_R, physGpr(RBP), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
    return true;
}
#else
// SysV stub body.
bool marshalSysVBody(MachBuffer& mb) {
    using x64::RAX;  using x64::RCX;  using x64::RDX;  using x64::RBX;
    using x64::RSP;  using x64::RBP;  using x64::RSI;  using x64::RDI;
    using x64::R8;   using x64::R9;   using x64::R11;

    // ============================ SysV distributor =======================
    // MarshalCtx (SysV shape, jit_compiler.h): fn +0, gpr[6] +8, xmm[8] +56,
    // stackArgs +120, numStack +128, numGpr +132, numXmm +136, fpReturn +140.
    // ctx pointer arrives in RDI. No shadow space. Overflow (numStack) is
    // nonzero only for all-integer >6-arg calls (mixed int/FP overflow is
    // rejected at compile time). Push those right-to-left, then load all 6 GPR +
    // 8 XMM arg regs unconditionally (unused slots are zeroed in the
    // zero-initialized ctx), set AL = numXmm (SysV variadic vector count), call.
    emit_synth(Op::PUSH_R, physGpr(RBP), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::PUSH_R, physGpr(RBX), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::MOV_RR, physGpr(RBP),
               physGpr(RSP), NO_REG, 0, 0, 8, mb);
    // ctx -> RBX (callee-saved; survives the call).
    emit_synth(Op::MOV_RR, physGpr(RBX),
               physGpr(RDI), NO_REG, 0, 0, 8, mb);

    // Align + push overflow args (numStack +128, stackArgs +120). The two
    // pushes above leave RSP 8 (mod 16).
    if (!marshalEmitOverflowPush(mb, physGpr(RBX), 128, 120)) return false;

    // Integer args RDI/RSI/RDX/RCX/R8/R9 <- gpr[0..5].
    emit_synth(Op::MOV_RM, physGpr(RDI), physGpr(RBX), NO_REG, 0, 8,  8, mb);
    emit_synth(Op::MOV_RM, physGpr(RSI), physGpr(RBX), NO_REG, 0, 16, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(RDX), physGpr(RBX), NO_REG, 0, 24, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(RCX), physGpr(RBX), NO_REG, 0, 32, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(R8),  physGpr(RBX), NO_REG, 0, 40, 8, mb);
    emit_synth(Op::MOV_RM, physGpr(R9),  physGpr(RBX), NO_REG, 0, 48, 8, mb);

    // FP args XMM0..7 <- xmm[0..7] (MOVSD_RM's dest class is XMM per the op).
    for (int k = 0; k < 8; ++k)
        emit_synth(Op::MOVSD_RM, physVec(k), physGpr(RBX),
                   NO_REG, 0, 56 + k * 8, 8, mb);

    // AL = numXmm: mov eax, [rbx+136] zero-extends; numXmm <= 8 fits in AL.
    emit_synth(Op::MOV_RM, physGpr(RAX), physGpr(RBX), NO_REG, 0, 136, 4, mb);
    // fn -> R11 (caller-saved, not an arg reg); call it.
    emit_synth(Op::MOV_RM, physGpr(R11), physGpr(RBX), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::CALL_R, physGpr(R11), NO_REG, NO_REG, 0, 0, 8, mb);

    // Publish the full SysV return-register set into the ctx, BEFORE anything
    // below reuses them.
    //
    // A C caller of this stub sees one int64_t, which is only RAX. A SysV
    // aggregate of 9..16 bytes comes back in a PAIR -- RAX:RDX, XMM0:XMM1, or
    // one of each -- so the second half is invisible to the interpreter unless
    // the stub writes it down here: `lldiv(17,5)` would read quot from RAX
    // and rem from a stale emulated RDX.
    //
    // Written unconditionally: these are caller-saved registers that no caller
    // may rely on across a call, so recording them costs four stores and can
    // mislead nobody. Deciding which halves are live would need the return
    // type's classification, which the stub does not have and does not need.
    emit_synth(Op::MOV_MR, physGpr(RBX), physGpr(RAX),
               NO_REG, 0, 144, 8, mb);                       // retGpr[0] = RAX
    emit_synth(Op::MOV_MR, physGpr(RBX), physGpr(RDX),
               NO_REG, 0, 152, 8, mb);                       // retGpr[1] = RDX
    emit_synth(Op::MOVSD_MR, physGpr(RBX), physVec(0),
               NO_REG, 0, 160, 8, mb);                       // retXmm[0] = XMM0
    emit_synth(Op::MOVSD_MR, physGpr(RBX), physVec(1),
               NO_REG, 0, 168, 8, mb);                       // retXmm[1] = XMM1

    // If fpReturn, move the XMM0 result to RAX (the C caller reads int64_t).
    // RCX is caller-saved -> free to reuse after the call.
    emit_synth(Op::MOV_RM, physGpr(RCX), physGpr(RBX), NO_REG, 0, 140, 4, mb);
    // Epilogue: mov rsp,rbp collapses the align pad; restore callee-saved.
    if (!marshalFpReturnAndUnwind(mb, physGpr(RCX))) return false;
    emit_synth(Op::POP_R, physGpr(RBX), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::POP_R, physGpr(RBP), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
    return true;
}
#endif

// Interpreter -> JIT marshalling stub. Receives a MarshalCtx* in RCX
// (Win64 ABI first arg) ; distributes the four register args, pushes
// overflow args right-to-left with 16-byte stack alignment, calls
// the target function, and (if fpReturn) moves the XMM0 result to
// RAX. Self-emitted directly through the inphorm encoder.
//
// The MarshalCtx layout (defined in jit_compiler.h) is :
//
//   offset 0  : void* fn          ; target function pointer
//   offset 8  : int64 regArgs[4]  ; (offsets 8/16/24/32)
//   offset 40 : uint32 xmmMask    ; bit i set = arg i is FP
//   offset 44 : uint32 fpReturn
//   offset 48 : int64* overflowArgs
//   offset 56 : uint32 numOverflow
//   offset 60 : uint32 isVariadic ; variadic mirrors FP args to both
//                                   GPR and XMM
//
// ---- Cross-platform boundary ------------------------------------
// The Win64 body assumes the Win64 ABI : RCX = ctx pointer ; RCX/RDX/R8/
// R9 are the four GPR arg regs ; XMM0-3 are the four FP arg regs ;
// shadow space of 32 bytes lives at [RSP+0..32) before the call ;
// RBX/RSI/RDI are callee-saved. Sys-V (its own body) has a
// different entry-arg reg (RDI), no shadow space, six GPR arg regs
// (RDI/RSI/RDX/RCX/R8/R9), eight XMM arg regs (XMM0-7), and a
// different callee-save set. The byte emission below is pure
// x86-64 ; everything else is Win64-specific.
void* JitCompiler::generateMarshalStub() {
    MachBuffer mb;
#ifdef _WIN32
    if (!marshalWin64Body(mb)) return nullptr;
#else
    if (!marshalSysVBody(mb)) return nullptr;
#endif

    mb.finalize();
    const size_t codeSize = mb.size();

    void* cachedCode = codeCache().allocate(codeSize, 0);
    if (!cachedCode) return nullptr;
    std::memcpy(cachedCode, mb.data(), codeSize);

    JIT_DEBUG_PRINT("Marshal stub (self-emit): %zu bytes at %p\n",
                    codeSize, cachedCode);
    return cachedCode;
}

JitCompiler::CompileStats JitCompiler::compileAll(IR& ir) {
    CompileStats stats;
    stats.totalFunctions = static_cast<int>(ir.functions.size());
    if (jit_disabled()) return stats;

    pendingDirectCalls_.clear();
    jitEligibleFuncIds_.clear();

    // High-level compile-timing breakdown, gated by PHORM_COMPILE_TIMINGS.
    static const bool ct = kCompileTimings.asBool();
    if (ct) { g_stepSnapNs = 0; g_stepPassNs = 0; g_stepEmitNs = 0; }
    uint64_t _t0 = ct ? pcNowNs() : 0;
    // Build dispatch table from registry-assigned funcIds
    JitFunctionTable& table = functionTable();
    table.buildFromIR(ir);
    uint64_t _t1 = ct ? pcNowNs() : 0;

    // Install the shared JIT dispatch table so every runtime subsystem
    // (coroutines, actors, threads, signals, closure env helpers)
    // resolves funcId → native code through one pointer.
    publishDispatchTable(table);

    // Register the JIT-address-to-symbol lookup so phorm_dump_allocs can
    // print Phorm function names alongside leaked allocation call sites.
    phorm_set_jit_func_lookup(&imageSymbolLookup);

    // Initialize the FASM context switch stub for JIT coroutines and actors.
    phorm_context_switch_init();

    // Pass 1: Find functions eligible by supported ops alone.
    FlatSet<ISymbol> eligible;
    for (auto& func : ir.functions) {
        if (isEligible(*func, ir.types)) {
            eligible.insert(func->name);
            // Direct call: an eligible func receives a final JIT setEntry in
            // Pass 2, so calls TO it can be emit-time direct (in-module,
            // in rel32 range). Record its funcId for jitDirectCallFuncIds.
            if (func->funcId != UINT32_MAX) {
                jitEligibleFuncIds_.insert(func->funcId);
            }
        }
    }

    uint64_t _t2 = ct ? pcNowNs() : 0;
    // Pass 2: Compile eligible functions. The per-function EMIT fans out across the
    // compile pool (Loop B); with PHORM_PARALLEL_THREADS=1
    // the pool has no workers so it runs serially. emitForPlacement mutates only its own
    // emit context + its own `func` (the pre-emit passes' snapshot/restore is
    // per-function). PLACEMENT follows the join, serially and in `work` order: placed as
    // each emit finished, the layout would be the completion order, and every function's
    // alignment would change from run to run (program_determinism_selftest, LAYOUT). setEntry
    // is lock-free (the table is pre-sized in buildFromIR, distinct funcIds); and
    // func->callable is distinct per func. Pass 4 (patchDirectCalls) is the trailing
    // barrier that stamps rel32 once every entry is final, so it stays serial after the
    // join.
    std::atomic<uint64_t> maxFuncNs{0}, sumFuncNs{0};
    std::vector<Function*> work;
    work.reserve(ir.functions.size());
    for (auto& func : ir.functions) {
        if (eligible.find(func->name) != eligible.end()) work.push_back(func.get());
    }
    std::vector<JitEmitContext> emitCtxs(work.size());
    std::vector<JitSelfEmitResult> emitted(work.size());
    std::vector<char> emittedOk(work.size(), 0);
    compilePoolDispatch(static_cast<int64_t>(work.size()), [&](int64_t i) {
        // Always time the per-function emit: sumFuncNs is the Loop-B term of the
        // CPU/Wall parallel-speedup ratio (returned in stats.emitCpuNs), not just a
        // ct-gated diagnostic. One steady_clock read per function -- negligible.
        uint64_t _s = pcNowNs();
        emittedOk[i] = emitForPlacement(*work[i], emitCtxs[i], emitted[i]) ? 1 : 0;
        uint64_t _d = pcNowNs() - _s;
        uint64_t prev = maxFuncNs.load(std::memory_order_relaxed);
        while (_d > prev && !maxFuncNs.compare_exchange_weak(prev, _d)) {}
        sumFuncNs.fetch_add(_d, std::memory_order_relaxed);
    });
    int compiledCount = 0;
    for (size_t i = 0; i < work.size(); ++i) {
        if (!emittedOk[i]) continue;
        Function* func = work[i];
        void* code = placeEmitted(*func, emitted[i], emitCtxs[i]);
        emitted[i] = JitSelfEmitResult();   // its bytes are copied; free them as we go
        if (!code) continue;
        func->nativeCode = code;
        table.setEntry(func->funcId, code);
        // Store JIT code pointer on the callable (coexists with Function*).
        if (func->callable) {
            func->callable->jitCode = code;
            JIT_DEBUG_PRINT("Set jitCode=%p on '%s' callable@%p\n",
                            code, func->name.c_str(), (void*)func->callable);
        }
        ++compiledCount;
    }
    stats.compiled += compiledCount;
    stats.emitCpuNs = sumFuncNs.load(std::memory_order_relaxed);  // Loop-B summed emit CPU
    // Install the batched SEH unwind table for every arena function collected
    // during Pass 2 (one RtlAddFunctionTable instead of N), for both the serial
    // and parallel paths, before Pass 4 reads final entries. Standalone-page
    // functions (regionBase == nullptr) already registered individually.
    installJitUnwindBatch(codeCache().arenaBase());
    static const int parallelThreadsCount = kParallelThreads.asInt();
    if (ct) {
        uint64_t _t3 = pcNowNs();
        // sumFunc >> Pass2emit wall => work parallelized ; sumFunc ~= wall => serial.
        // maxFunc ~= Pass2emit wall => a single giant function is the floor.
        fprintf(stderr, "[compile-timing] buildFromIR=%llu us  Pass1=%llu us  Pass2emit=%llu us  "
                        "maxFunc=%llu us  sumFunc=%llu us  threads=%d\n"
                        "                 step-CPU(summed): snapshot=%llu  passes=%llu  selfEmit=%llu us\n",
                (unsigned long long)((_t1 - _t0) / 1000),
                (unsigned long long)((_t2 - _t1) / 1000),
                (unsigned long long)((_t3 - _t2) / 1000),
                (unsigned long long)(maxFuncNs.load() / 1000),
                (unsigned long long)(sumFuncNs.load() / 1000),
                (int)parallelThreadsCount,
                (unsigned long long)(g_stepSnapNs.load() / 1000),
                (unsigned long long)(g_stepPassNs.load() / 1000),
                (unsigned long long)(g_stepEmitNs.load() / 1000));
    }

    // Pass 3: Generate trampolines for non-JIT functions so JIT code can call them.
    if (interp_) {
        for (auto& func : ir.functions) {
            if (func->funcId == UINT32_MAX) continue;
            if (table.getEntry(func->funcId) != nullptr) continue;  // Already compiled
            if (func->blocks.empty() || !func->entryBlock) continue;

            void* tramp = generateTrampoline(*func);
            if (tramp) {
                table.setEntry(func->funcId, tramp);
                stats.trampolined++;
            }
        }
    }

    JIT_DEBUG_PRINT("Compiled %d/%zu functions, %d trampolines\n",
                    stats.compiled, ir.functions.size(), stats.trampolined);

    // Fail-loud guard for UNLINKED call targets. The dispatch table is now final
    // (Pass 2 set JIT entries, Pass 3 set trampolines; nothing re-setEntry's
    // afterward). Every recorded call site (pendingDirectCalls_ collects one per
    // table-dispatched call reloc -- direct, indirect, and DROP-dtor alike, so this
    // one check covers all lower_call_* paths) whose callee has NO final entry is a
    // genuinely unlinked function: its body was left null at materialize and never
    // re-synthesized -- e.g. a BUILTIN-attributed enum-dtor specialization the
    // canonical (module,mangled) SpecEntry serve structurally cannot reach. Left
    // silent, the emitted indirect call goes through a null slot -> a nameless
    // segfault far from the origin. Surface it here, NAMED, at the origin, before
    // any code runs.
    for (const auto& pc : pendingDirectCalls_) {
        if (table.getEntry(pc.calleeFuncId) != nullptr) continue;
        const CallableInfo* callee = ir.callables.getByFuncId(pc.calleeFuncId);
        // A DROP dispatches through `type->destructor_`, so when the unlinked
        // callee is a destructor the question is always "the destructor of
        // WHICH type" -- and the answer is not in the call site, which carries
        // only a funcId. Name every type bound to this callable. More than one
        // is itself the finding: a destructor reached from a type it was never
        // written for is a mis-bound `destructor_`, not a missing body.
        std::string boundTypes;
        if (callee) {
            ir.callables.types().forEachType(
                [&](ISymbol name, ISymbol module, TypeInfo::ConstPointer t) {
                    (void)module;
                    if (!t || t->destructor_ != callee) return;
                    if (!boundTypes.empty()) boundTypes += ", ";
                    boundTypes += name.c_str();
                });
        }
        throw std::runtime_error(
            std::string("compileAll : unlinked call target '")
            + (callee ? callee->mangledName.c_str() : "?")
            + "' (funcId " + std::to_string(pc.calleeFuncId)
            + ", module '" + (callee && !callee->module.empty() ? callee->module.c_str() : "(none)")
            + "') called from '" + (pc.caller ? pc.caller->name.c_str() : "?") + "'"
            + (boundTypes.empty() ? std::string()
                                  : (" ; destructor_ of type(s): " + boundTypes))
            + " -- callee has no code and no trampoline: its body was left null at"
            + " materialize and never synthesized (unreachable cross-module/BUILTIN lifecycle glue)");
    }

    // Pass 4: rewrite indirect CALL sequences to direct `call rel32` now that
    // every dispatch-table entry is final for this instance (Pass 2 set JIT
    // entries, Pass 3 set trampolines; nothing re-setEntry's afterward).
    int patched = patchDirectCalls();
    JIT_DEBUG_PRINT("Direct-call patcher: %d/%zu sites patched\n",
                    patched, pendingDirectCalls_.size());
    (void)patched;

    // Any function whose unwind metadata was rejected during this
    // compileAll batch raises a single batched diagnostic listing all
    // rejections + their reasons. We surface this AFTER JIT compilation
    // finishes (rather than aborting at each filter site) so a Phorm
    // module with multiple offending functions reports them all at once
    // instead of dying at the first.
    throwIfJitUnwindFilterErrors();

    // After every function has been audited, emit the aggregate summary + synthesised CFG-ms
    // savings. Gated on CFG_DEBUG=1 ; zero cost otherwise.
    printVRegAuditSummary();

    return stats;
}

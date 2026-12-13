// Uncomment to compile in the lifecycle phase profiler below (RDTSC breakdown
// of coroutine create/destroy, printed at shutdown). Off in the shipped build.
// #define PHORM_CORO_PROFILE

#include <platphorm/coroutine_runtime.h>

#include <platphorm/actor_runtime.h>   // g_currentActorState
#include <platphorm/context_switch.h>
#include <platphorm/fiber_lock_audit.h>
#include <platphorm/jit_debug.h>
#include <platphorm/noinline.h>
#include <platphorm/phorm_asan.h>   // PHORM_ASAN_BUILD; the fiber-switch annotations
#include <platphorm/runtime_callbacks.h>
#include <platphorm/runtime_helpers.h>
#include <platphorm/tls_runtime.h>   // the preemption slots: the stack limit follows the stack

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297) // extern "C" functions that throw
#endif

#include <atomic>
#include <iterator>   // std::size
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#ifdef _MSC_VER
#include <intrin.h>   // _AddressOfReturnAddress
#endif

// Coroutine-safe trace: bypasses CRT (fprintf is unsafe on coroutine stacks).
// Uses low-level _write to fd 2 (stderr). POSIX spells it write() in <unistd.h>.
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#define _write ::write
#endif

#define CORO_TRACE(msg) \
    do { \
        if (jit_debug_enabled()) { \
            static const char _m[] = "[CORO] " msg "\n"; \
            _write(2, _m, sizeof(_m) - 1); \
        } \
    } while(0)

// ============================================================================
// ExecutableResult Tag Constants
// ============================================================================

static constexpr uint8_t RESULT_TAG_VALUE = 0;
static constexpr uint8_t RESULT_TAG_DONE  = 1;

// ============================================================================
// Global State
// ============================================================================

thread_local CoroutineContext* g_currentCoro = nullptr;

PHORM_NOINLINE CoroutineContext* currentCoroNow() { return g_currentCoro; }

PHORM_NOINLINE void setCurrentCoroNow(CoroutineContext* ctx) { g_currentCoro = ctx; }

// ============================================================================
// Coroutine registry — lock-free slot table
// ============================================================================
//
// Lock-free rather than a map behind a mutex, for two reasons beyond
// contention:
//
//   * Cost. A map would take a locked hash lookup on every create, destroy,
//     resume, status and send: ~556 ns per instance lifecycle and ~62 ns per
//     resume, which dominates a recursive-producer workload.
//   * Fiber safety. A lock held across a fiber throw or HW fault STRANDS under
//     Mechanism B, which abandons the C++ stack. With no lock in the path,
//     there is nothing to strand.
//
// The handle packs a generation and a slot index:
//
//     id = (generation << 32) | slotIndex
//
// Lookup is a bounds check, a chunk index, and a generation compare. The
// generation is bumped on free, so a handle naming a recycled slot fails the
// compare instead of silently aliasing whatever now lives there — the ABA
// protection a bare index would lack. Generations start at 1, so a valid id is always >= 2^32
// and therefore never 0; phorm_coro_destroy's zero check still holds.
//
// Slots NEVER move. phorm_coro_resume holds its CoroutineContext* across the
// context switch and g_currentCoro holds one for the fiber's whole life, so
// storage is chunked and chunks are install-once: a growing vector would
// reallocate under a live coroutine. Chunks are freed only by
// phorm_coro_cleanup at shutdown.
//
// Lifetime races are not the registry's to prevent: lookup returns a pointer
// the caller uses after the check, so destroying a coroutine concurrently with
// a resume of the same handle is a program bug. The registry structure is
// lock-free, not the context's lifetime.

static constexpr uint32_t kSlotsPerChunk = 256;
static constexpr uint32_t kMaxChunks     = 4096;   // 1M live coroutines
static constexpr uint32_t kSlotFree      = 0;
static constexpr uint32_t kSlotLive      = 1;

struct CoroSlot {
    CoroutineContext ctx;
    // Bumped on free. The handle carries the value seen at allocation.
    std::atomic<uint32_t> generation{1};
    std::atomic<uint32_t> state{kSlotFree};
    // Free-list link (slot index). Only meaningful while state == kSlotFree.
    std::atomic<uint32_t> nextFree{0};
};

static std::atomic<CoroSlot*> s_chunks[kMaxChunks];
// Next never-yet-used slot index. Slots below this have been constructed.
static std::atomic<uint32_t> s_slotHighWater{0};
// Treiber stack of free slot indices. Packs a tag in the high 32 bits so a
// concurrent pop/push pair cannot ABA the head. kFreeListEmpty is the
// terminator; slot indices are biased by 1 so index 0 is representable.
static constexpr uint32_t kFreeListEmpty = 0;
static std::atomic<uint64_t> s_freeHead{0};

static CoroSlot* chunkFor(uint32_t chunkIdx, bool create) {
    CoroSlot* chunk = s_chunks[chunkIdx].load(std::memory_order_acquire);
    if (chunk || !create) return chunk;
    auto* fresh = new CoroSlot[kSlotsPerChunk];
    CoroSlot* expected = nullptr;
    if (s_chunks[chunkIdx].compare_exchange_strong(expected, fresh,
                                                    std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
        return fresh;
    }
    // Lost the install race; the winner's chunk is the live one.
    delete[] fresh;
    return expected;
}

static CoroSlot* slotAt(uint32_t slotIdx, bool create) {
    uint32_t chunkIdx = slotIdx / kSlotsPerChunk;
    if (chunkIdx >= kMaxChunks) return nullptr;
    CoroSlot* chunk = chunkFor(chunkIdx, create);
    if (!chunk) return nullptr;
    return &chunk[slotIdx % kSlotsPerChunk];
}

// Pop a recycled slot index, or UINT32_MAX when the free list is empty.
static uint32_t popFreeSlot() {
    uint64_t head = s_freeHead.load(std::memory_order_acquire);
    for (;;) {
        uint32_t biased = static_cast<uint32_t>(head & 0xFFFFFFFFu);
        if (biased == kFreeListEmpty) return UINT32_MAX;
        uint32_t slotIdx = biased - 1;
        CoroSlot* slot = slotAt(slotIdx, false);
        if (!slot) return UINT32_MAX;   // cannot happen: freed slots are constructed
        uint64_t tag = (head >> 32) + 1;
        uint64_t next = (tag << 32) |
                        static_cast<uint64_t>(slot->nextFree.load(std::memory_order_relaxed));
        if (s_freeHead.compare_exchange_weak(head, next,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
            return slotIdx;
        }
    }
}

static void pushFreeSlot(uint32_t slotIdx, CoroSlot* slot) {
    uint64_t head = s_freeHead.load(std::memory_order_acquire);
    for (;;) {
        slot->nextFree.store(static_cast<uint32_t>(head & 0xFFFFFFFFu),
                             std::memory_order_relaxed);
        uint64_t tag = (head >> 32) + 1;
        uint64_t next = (tag << 32) | static_cast<uint64_t>(slotIdx + 1);
        if (s_freeHead.compare_exchange_weak(head, next,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
            return;
        }
    }
}

// Claim a slot for a new coroutine. Returns the slot and writes its handle.
// Throws if the table is exhausted rather than returning a bogus handle.
static CoroSlot* acquireSlot(int64_t& idOut) {
    uint32_t slotIdx = popFreeSlot();
    if (slotIdx == UINT32_MAX) {
        slotIdx = s_slotHighWater.fetch_add(1, std::memory_order_acq_rel);
        if (slotIdx / kSlotsPerChunk >= kMaxChunks) {
            throw std::runtime_error("Coroutine registry exhausted");
        }
    }
    CoroSlot* slot = slotAt(slotIdx, true);
    if (!slot) throw std::runtime_error("Failed to allocate coroutine slot");

    uint32_t gen = slot->generation.load(std::memory_order_relaxed);
    idOut = (static_cast<int64_t>(gen) << 32) | static_cast<int64_t>(slotIdx);
    return slot;
}

// ============================================================================
// Lifecycle phase profiler -- compiled out unless PHORM_CORO_PROFILE
// ============================================================================
//
// Attributes the per-instance create/destroy cost to its phases. Build with
// /D PHORM_CORO_PROFILE (or -DPHORM_CORO_PROFILE) to enable; every CORO_PHASE
// is ((void)0) otherwise, so the shipped build carries none of it.
//
// NOT a runtime flag on purpose: each probe is two RDTSCs plus two atomic adds
// around phases that are themselves a handful of instructions, so a branch per
// phase would cost more than some of the phases being measured -- and it is a
// diagnostic, not a feature anyone should switch on in production.

#ifdef PHORM_CORO_PROFILE

enum CoroPhase {
    kPhCreatePrologue = 0,  // memset + dispatch-table resolve
    kPhCreateStack,         // allocateJitStack / coroInitInterp
    kPhCreateStackAlloc,    //   ... of which: allocateJitStack alone
    kPhCreateStackSetup,    //   ... of which: getPageSize + RSP/RIP setup
    kPhCreateSlot,          // acquireSlot (free-list pop or high-water bump)
    kPhCreatePublish,       // move the context into the slot + publish
    kPhDestroyClaim,        // bounds/generation check + state CAS
    kPhDestroyMoveOut,      // move the context out of the slot
    kPhDestroyFrameDtor,    // body's per-suspend frame destructor
    kPhDestroyEnvFree,      // phorm_free of the environment buffer
    kPhDestroyStack,        // freeJitStack / coroDestroyInterp
    kPhCount
};

static const char* const kCoroPhaseNames[kPhCount] = {
    "create: prologue (memset + dispatch resolve)",
    "create: stack acquire",
    "create:   ... allocateJitStack",
    "create:   ... getPageSize + RSP setup",
    "create: slot acquire",
    "create: publish (context move-in)",
    "destroy: claim (generation + state CAS)",
    "destroy: context move-out",
    "destroy: frame dtor",
    "destroy: env free",
    "destroy: stack release",
};

static std::atomic<uint64_t> s_phaseCycles[kPhCount];
static std::atomic<uint64_t> s_phaseCounts[kPhCount];

static inline uint64_t coroTick() {
#ifdef _MSC_VER
    return __rdtsc();
#else
    return __builtin_ia32_rdtsc();
#endif
}

struct CoroPhaseTimer {
    CoroPhase phase;
    uint64_t  start;
    explicit CoroPhaseTimer(CoroPhase p) : phase(p), start(coroTick()) {}
    ~CoroPhaseTimer() {
        s_phaseCycles[phase].fetch_add(coroTick() - start, std::memory_order_relaxed);
        s_phaseCounts[phase].fetch_add(1, std::memory_order_relaxed);
    }
};

#define CORO_PHASE(p) CoroPhaseTimer _phase_timer{p}

// Cost of an empty timed scope, so a phase's number can be read net of the
// probe itself. Each CORO_PHASE pays two RDTSCs plus two relaxed atomic adds,
// which is NOT negligible against a phase that is a handful of instructions.
static double measureProbeOverhead() {
    static constexpr int kCal = 20000;
    uint64_t start = coroTick();
    for (int i = 0; i < kCal; ++i) {
        CoroPhaseTimer t{kPhCreatePrologue};
        (void)t;
    }
    uint64_t elapsed = coroTick() - start;
    // Undo the calibration's own contribution to the real counters.
    s_phaseCycles[kPhCreatePrologue].store(0, std::memory_order_relaxed);
    s_phaseCounts[kPhCreatePrologue].store(0, std::memory_order_relaxed);
    return (double)elapsed / (double)kCal;
}

static void reportCoroPhases() {
    uint64_t total = 0;
    for (int i = 0; i < kPhCount; ++i) {
        total += s_phaseCycles[i].load(std::memory_order_relaxed);
    }
    if (total == 0) return;

    // Snapshot before calibration clobbers the prologue counters.
    uint64_t cyc[kPhCount];
    uint64_t cnt[kPhCount];
    for (int i = 0; i < kPhCount; ++i) {
        cyc[i] = s_phaseCycles[i].load(std::memory_order_relaxed);
        cnt[i] = s_phaseCounts[i].load(std::memory_order_relaxed);
    }
    double probe = measureProbeOverhead();

    std::fprintf(stderr,
        "\n[coro-profile] lifecycle phases (%llu total cycles, probe overhead %.1f cyc/scope)\n",
        (unsigned long long)total, probe);
    for (int i = 0; i < kPhCount; ++i) {
        if (cnt[i] == 0) continue;
        double raw = (double)cyc[i] / (double)cnt[i];
        double net = raw - probe;
        if (net < 0.0) net = 0.0;
        std::fprintf(stderr,
                     "  %-44s n=%-8llu %9.1f cyc/op raw  %9.1f net  %5.1f%%\n",
                     kCoroPhaseNames[i], (unsigned long long)cnt[i],
                     raw, net, 100.0 * (double)cyc[i] / (double)total);
    }
}

// phorm_coro_cleanup has no callers, so the report hangs off a static
// destructor instead.
static struct CoroPhaseReporter {
    ~CoroPhaseReporter() { reportCoroPhases(); }
} s_coroPhaseReporter;

#else   // !PHORM_CORO_PROFILE

#define CORO_PHASE(p) ((void)0)

#endif  // PHORM_CORO_PROFILE

static void releaseSlot(uint32_t slotIdx, CoroSlot* slot) {
    // Bump the generation BEFORE publishing the slot as free, so a lookup
    // racing with the release fails the generation compare rather than seeing
    // a free slot that still matches the old handle.
    slot->generation.fetch_add(1, std::memory_order_acq_rel);
    slot->state.store(kSlotFree, std::memory_order_release);
    pushFreeSlot(slotIdx, slot);
}

// JIT dispatch table: shared across all subsystems via
// phorm_get_jit_dispatch_table() in runtime_helpers.h.

// Interpreter context switch is in interpreter_runtime.cpp

// ============================================================================
// JIT Entry Trampoline
// ============================================================================
//
// When a JIT coroutine is first resumed, the context switch jumps here.
// Calls the native body function, marks dead on return, switches back.

extern "C" void phorm_coro_entry() {
    CoroutineContext* ctx = g_currentCoro;
    if (!ctx) std::abort();
    // First-time arrival on this fiber's stack — clear ASan's
    // stack_switching_ flag set by the caller's start_switch_fiber and
    // capture the caller's stack range so future coro→caller switches
    // restore it as ASan's tracked stack instead of NULL/0.
#ifdef PHORM_ASAN_BUILD
    phorm_fiber_entry_finish(&ctx->callerPeer);
#else
    phorm_fiber_entry_finish();
#endif

    // Call the JIT-compiled body function.
    // envPtr is passed as the first argument (RCX on Win64).
    //
    // C++ exceptions must complete EH on this fiber (JIT .pdata + this
    // catch). Stash the exception and switch back to the caller so
    // phorm_coro_resume can rethrow on the caller stack — that lets an
    // enclosing phorm_actor_entry catch stamp ExitReason without the
    // fiber SEH handler abandoning an in-flight 0xE06D7363 throw.
    try {
        typedef void (*BodyFn)(void*);
        ((BodyFn)ctx->funcPtr)(reinterpret_cast<void*>(ctx->environmentPtr));
        ctx->status = ExecutableStatus::Dead;
    } catch (...) {
        ctx->status = ExecutableStatus::Dead;
        ctx->pendingException = std::current_exception();
    }

    // Body done (or threw into pendingException). Oneway back — resume's
    // paired enter finishes with nullptr when status is Dead.
    phorm_context_switch_oneway(&ctx->coroCtx, &ctx->callerCtx,
                                 PHORM_PEER_BOTTOM(ctx->callerPeer),
                                 PHORM_PEER_SIZE(ctx->callerPeer));
    std::abort();
}

// ============================================================================
// Lookup Helper
// ============================================================================

CoroutineContext* phorm_coro_lookup(int64_t id) {
    if (id == 0) return nullptr;
    uint32_t slotIdx = static_cast<uint32_t>(static_cast<uint64_t>(id) & 0xFFFFFFFFu);
    uint32_t gen     = static_cast<uint32_t>(static_cast<uint64_t>(id) >> 32);
    if (slotIdx >= s_slotHighWater.load(std::memory_order_acquire)) return nullptr;

    CoroSlot* slot = slotAt(slotIdx, false);
    if (!slot) return nullptr;
    // Generation first: a recycled slot fails here even if it is currently
    // live under a different handle.
    if (slot->generation.load(std::memory_order_acquire) != gen) return nullptr;
    if (slot->state.load(std::memory_order_acquire) != kSlotLive) return nullptr;
    return &slot->ctx;
}

// Mirror of phorm_actor_invoke_frame_dtor for the coroutine fiber: run the
// body's __frame_dtor for the suspend point it is parked at (JIT mode only;
// the funcId->dtor map and the live-slot set are JIT artifacts). No-op if the
// coro never suspended (currentSuspendId < 0) or the body has no dtor. Clears
// the suspend state so a later phorm_coro_destroy does not double-run it.
void phorm_coro_invoke_frame_dtor(CoroutineContext* ctx) {
    if (!ctx || ctx->currentSuspendId < 0 || ctx->frameRbp == nullptr) return;
    uint32_t dtorId = phorm_get_frame_dtor(ctx->bodyFuncId);
    void** jitTable = phorm_get_jit_dispatch_table();
    if (dtorId != UINT32_MAX && jitTable) {
        void* dtorAddr = jitTable[dtorId];
        if (dtorAddr) {
            using DtorFn = void(*)(int32_t, void*);
            reinterpret_cast<DtorFn>(dtorAddr)(ctx->currentSuspendId, ctx->frameRbp);
        }
    }
    ctx->currentSuspendId = -1;
    ctx->frameRbp = nullptr;
}

// ============================================================================
// Create
// ============================================================================

extern "C" int64_t phorm_coro_create(void* funcPtr, void* envPtr, int64_t envDropFn, void* interp) {
    if (!funcPtr) {
        throw std::runtime_error("Cannot create coroutine with null function pointer");
    }

    CoroutineContext ctx;
    void* interpHandle = interp;
    { CORO_PHASE(kPhCreatePrologue);
    std::memset(reinterpret_cast<char*>(&ctx), 0,
                offsetof(CoroutineContext, arguments));
    ctx.status = ExecutableStatus::Created;
    ctx.environmentPtr = reinterpret_cast<int64_t>(envPtr);
    ctx.envDropFn = envDropFn;

    void** jitTable = phorm_get_jit_dispatch_table();
    if (!interpHandle && jitTable) {
        // JIT mode: funcPtr is a funcId (dispatch table index).
        // Resolve to native code pointer via the dispatch table; stash
        // the funcId for later __frame_dtor lookup in phorm_coro_destroy
        // (the resolved native address is no longer a valid lookup key).
        auto funcId = reinterpret_cast<uintptr_t>(funcPtr);
        ctx.bodyFuncId = static_cast<uint32_t>(funcId);
        ctx.funcPtr = jitTable[funcId];
    } else {
        // Interpreter mode: funcPtr is a Function* (already resolved by intrinsic handler).
        ctx.funcPtr = funcPtr;
    }
    ctx.stackSize = CORO_STACK_SIZE;
    ctx.yieldedValue = 0;
    ctx.sentValue = 0;
    ctx.hasSentValue = false;
    ctx.sentDropFn = 0;
    ctx.sentBoxed = false;

    // Initialize MXCSR and x87 CW to defaults (all exceptions masked).
    // Zero values unmask all FP exceptions, which fires any pending x87
    // exception immediately after fldcw in the context switch stub.
    ctx.coroCtx.mxcsr = 0x1F80;   // default: all exceptions masked, round-to-nearest
    ctx.coroCtx.x87cw = 0x037F;   // default: all exceptions masked, double precision, round-to-nearest
    }

    { CORO_PHASE(kPhCreateStack);
    if (interpHandle) {
        // Interpreter mode: delegate stack/state setup to interpreter callbacks
        auto* cbs = getRuntimeCallbacks();
        if (cbs && cbs->coroInitInterp) {
            cbs->coroInitInterp(interpHandle, &ctx, CORO_STACK_SIZE);
        }
    } else {
        // JIT mode: allocate a real stack with guard page
        { CORO_PHASE(kPhCreateStackAlloc);
        ctx.stackBase = allocateJitStack(CORO_STACK_SIZE);
        }
        if (!ctx.stackBase) {
            throw std::runtime_error("Failed to allocate coroutine stack");
        }
        claimFiberStack(ctx.stackBase, &ctx);
        CORO_PHASE(kPhCreateStackSetup);
        size_t guardSize = getPageSize();
        ctx.stackTop = ctx.stackBase + guardSize + CORO_STACK_SIZE;

        // Initialize real RSP: leave room for shadow space (32 bytes) above
        // the entry point, plus 8 for ABI alignment (16N+8 at entry).
        uintptr_t sp = reinterpret_cast<uintptr_t>(ctx.stackTop);
        sp &= ~static_cast<uintptr_t>(15);
        sp -= 40;
        ctx.coroCtx.rsp = static_cast<int64_t>(sp);

        // RIP = JIT entry trampoline
        ctx.coroCtx.rip = reinterpret_cast<int64_t>(&phorm_coro_entry);
    }
    }

    // Claim a slot and publish it. acquireSlot can throw (chunk allocation,
    // table exhausted) but holds no lock, so a fiber throw has nothing to
    // strand and the stack allocated above is released by the caller's
    // unwind exactly as before.
    int64_t id = 0;
    CoroSlot* slot = nullptr;
    { CORO_PHASE(kPhCreateSlot);
    slot = acquireSlot(id);
    }
    { CORO_PHASE(kPhCreatePublish);
    ctx.id = id;
    slot->ctx = std::move(ctx);
    // Release: the context must be fully written before a concurrent lookup
    // can observe the slot as live.
    slot->state.store(kSlotLive, std::memory_order_release);
    }
    return id;
}

// ============================================================================
// Resume
// ============================================================================

// The resume, the one body behind its four entry points, inlined into each: a fiber switched back
// to returns through every frame between it and native code, each a mispredicted return
// (noinline.h), so a wrapper calling it would cost one more. `frame` non-null: a marked resume,
// which records the actor body's suspend ids, `suspendIds`' low half during the resume and its
// high half after (phorm_coro_resume_marked).
static PHORM_ALWAYS_INLINE void coroResume(void* resumerContext, int64_t id, uint8_t* resultPtr,
                                           int64_t payloadOffset, int64_t payloadSize, int64_t suspendIds,
                                           void* frame) {
    CoroutineContext* ctx = phorm_coro_lookup(id);
    if (!ctx) {
        throw std::runtime_error("Invalid coroutine handle");
    }

    if (ctx->status == ExecutableStatus::Dead) {
        resultPtr[0] = RESULT_TAG_DONE;
        return;
    }

    // The actor is looked up once, before the switch (so a plain read: this is still the thread
    // it ran on): its ActorState is the same after it, on whichever worker the actor then runs,
    // where a thread-local read made earlier would not be.
    ActorState* const marking = frame ? g_currentActorState : nullptr;
    if (marking) actorRecordSuspend(marking, static_cast<int32_t>(suspendIds), frame);

    ctx->status = ExecutableStatus::Running;
    CoroutineContext* prevCoro = g_currentCoro;
    g_currentCoro = ctx;

    if (ctx->interpState) {
        // --- Interpreter mode: delegate entirely to callback, on the resumer's context ---
        if (!resumerContext)
            throw std::runtime_error("phorm_coro_resume: an interpreter coroutine resumed with no resumer "
                                     "context (from native code)");
        auto* cbs = getRuntimeCallbacks();
        if (!cbs || !cbs->coroResume)
            throw std::runtime_error("phorm_coro_resume: an interpreter coroutine and no interpreter callbacks");
        cbs->coroResume(nullptr, resumerContext, ctx, 0, false);
    } else {
        // --- JIT mode ---
        JIT_DEBUG_PRINT("phorm_coro_resume: JIT context switch callerCtx=%p coroCtx=%p\n",
                        (void*)&ctx->callerCtx, (void*)&ctx->coroCtx);
        JIT_DEBUG_PRINT("  coroCtx.rsp=0x%llX coroCtx.rip=0x%llX\n",
                        (unsigned long long)ctx->coroCtx.rsp,
                        (unsigned long long)ctx->coroCtx.rip);
        // In an actor, the stack-limit slot follows the stack the code runs on: an inline
        // preemption check compares RSP against it, and left at the actor's, every check in the
        // coroutine whose stack sits below that address would take the cold path. The resumer's
        // limit comes back with control -- on whichever worker that is now.
        const bool inActor = g_currentActorState != nullptr;
        int64_t resumerLimit = 0;
        if (inActor) {
            resumerLimit = phorm_preempt_slot_read(PHORM_PREEMPT_STACK_LIMIT);
            phorm_preempt_slot_write(PHORM_PREEMPT_STACK_LIMIT,
                                     static_cast<int64_t>(phormFiberStackLimit(ctx->stackBase)));
        }
        // Caller resuming coro. If the coro dies (oneway from entry /
        // VEH), finish ASan with nullptr to match dying-fiber start.
#ifdef PHORM_ASAN_BUILD
        {
            void* fss = nullptr;
            __sanitizer_start_switch_fiber(
                &fss,
                ctx->stackBase + getPageSize(),
                ctx->stackSize);
            phorm_context_switch(&ctx->callerCtx, &ctx->coroCtx);
            if (ctx->status == ExecutableStatus::Dead) {
                __sanitizer_finish_switch_fiber(nullptr, nullptr, nullptr);
            } else {
                __sanitizer_finish_switch_fiber(fss, nullptr, nullptr);
            }
        }
#else
        phorm_context_switch(&ctx->callerCtx, &ctx->coroCtx);
#endif
        if (inActor) phorm_preempt_slot_write(PHORM_PREEMPT_STACK_LIMIT, resumerLimit);
        JIT_DEBUG_PRINT("phorm_coro_resume: returned from context switch, status=%d\n",
                        (int)ctx->status);
    }

    // Through calls from here on: inside an actor, the coroutine may have yielded the actor's
    // fiber to its worker and been resumed on another, and a direct access would go through the
    // first thread's TLS block (noinline.h). prevCoro itself is right: it is this fiber's.
    setCurrentCoroNow(prevCoro);
    ActorState* const actorNow = currentActorStateNow();

    if (ctx->pendingException) {
        std::exception_ptr ep = std::move(ctx->pendingException);
        ctx->pendingException = nullptr;
        // Rethrow only where the exception can reach a catch that still cleans
        // up: an enclosing phorm_actor_entry (which stamps ExitReason and kills
        // the actor), or an INTERPRETER resumer, whose frames are ordinary C++
        // with working RAII.
        //
        // A JIT resumer with no enclosing actor is neither. Unwinding out of
        // resume() then runs through Phorm JIT frames, which carry no LSDA and
        // so run no Phorm drops -- it would strand this coroutine's OWN 64KB
        // fiber stack, owned by a `coroutine<T>` local in the resumer whose
        // drop the unwind skips. The body's own C++ EH has already completed
        // on the fiber (phorm_coro_entry caught it there) and the coro is marked
        // Dead, so the resumer sees Done -- which is exactly what Windows
        // produces, where the VEH abandons this throw via Mechanism B and
        // nothing is ever rethrown. The condition names the SITUATION rather
        // than the platform: Windows simply never reaches it for a JIT coro.
        if (actorNow || ctx->interpState) {
            // The rethrow lands in the RESUMER's frames. Where that resumer is a
            // JIT actor body those are Phorm JIT frames carrying no LSDA, so the
            // unwind runs none of their drops -- the same defect the __cxa_throw
            // interposer fixes for a throw raised ON a fiber, arriving here
            // through a different door (std::rethrow_exception goes through
            // __cxa_rethrow_primary_exception, which is NOT __cxa_throw).
            //
            // Nothing has unwound yet, so the actor's frame is still live and
            // its locals can be dropped correctly -- and the exception kills the
            // actor regardless, so dropping now is not early. Without this, a
            // coroutine that throws inside an actor strands its own 64KB fiber
            // stack, owned by a `coroutine<T>` local in the actor body.
            // The dtor clears the checkpoint, so the worker's later death
            // cleanup skips instead of running against a reused frame.
            //
            // An INTERPRETER actor is excluded: the frame_dtor/frameRbp
            // machinery is the JIT path's, and the interpreter unwinds its own
            // frames with working C++ RAII.
            if (actorNow && !actorNow->interpState) {
                phorm_actor_invoke_frame_dtor(actorNow);
            }
            std::rethrow_exception(ep);
        }
    }

    if (ctx->status == ExecutableStatus::Suspended) {
        resultPtr[0] = RESULT_TAG_VALUE;
        if (payloadSize <= 8) {
            std::memcpy(resultPtr + payloadOffset, &ctx->yieldedValue, payloadSize);
        } else {
            // YIELDING A VALUE HANDS OWNERSHIP OUT, so this is a byte-steal MOVE
            // and not a copy -- the same shape as Phorm's synthesized `__move_`
            // glue (bulk copy, then zero the source).
            //
            // Over 8 bytes the yield passes the ADDRESS of the coroutine's own
            // storage, so the memcpy alone leaves TWO owners of one heap pointer:
            // the result enum the caller now holds, and the coroutine frame,
            // whose destructor still has the value in its live-slot set. Both
            // free it. Zeroing the source is what makes the frame's drop a
            // null-drop, which Phorm's RAII contract guarantees is safe.
            //
            // It has to happen HERE, at the transfer, and not in code the
            // coroutine runs after its yield: a generator that is resumed once
            // and then dropped never executes another instruction, and that
            // case would double-free.
            void* src = reinterpret_cast<void*>(ctx->yieldedValue);
            std::memcpy(resultPtr + payloadOffset, src, payloadSize);
            std::memset(src, 0, static_cast<size_t>(payloadSize));
        }
    } else {
        resultPtr[0] = RESULT_TAG_DONE;
    }
    if (marking) actorRecordSuspend(marking, static_cast<int32_t>(suspendIds >> 32), frame);
}

extern "C" void phorm_coro_resume(int64_t id, uint8_t* resultPtr, int64_t payloadOffset, int64_t payloadSize) {
    coroResume(nullptr, id, resultPtr, payloadOffset, payloadSize, 0, nullptr);
}

void phorm_coro_resume_on(void* resumerContext, int64_t id, uint8_t* resultPtr, int64_t payloadOffset,
                          int64_t payloadSize) {
    coroResume(resumerContext, id, resultPtr, payloadOffset, payloadSize, 0, nullptr);
}

extern "C" void phorm_coro_resume_marked(int64_t id, uint8_t* resultPtr, int64_t payloadOffset,
                                          int64_t payloadSize, int64_t suspendIds, void* frame) {
    coroResume(nullptr, id, resultPtr, payloadOffset, payloadSize, suspendIds, frame);
}

void phorm_coro_resume_marked_on(void* resumerContext, int64_t id, uint8_t* resultPtr, int64_t payloadOffset,
                                 int64_t payloadSize, int64_t suspendIds, void* frame) {
    coroResume(resumerContext, id, resultPtr, payloadOffset, payloadSize, suspendIds, frame);
}

// ============================================================================
// Yield
// ============================================================================

extern "C" void phorm_coro_yield(int64_t value) {
    CoroutineContext* ctx = g_currentCoro;
    if (!ctx) {
        throw std::runtime_error("yield called outside of coroutine");
    }

    ctx->yieldedValue = value;
    ctx->status = ExecutableStatus::Suspended;

    if (ctx->interpState) {
        // Interpreter mode: yield is handled by the interpreter callback's resume loop.
        // This function should not be called directly in interpreter mode.
        std::fprintf(stderr, "phorm_coro_yield called in interpreter mode (bug)\n");
        std::abort();
    }

    // JIT mode: real stack switch back to caller. Paired: coro
    // will resume here when the caller next calls resume().
    PHORM_PAIRED_TO_PEER(&ctx->coroCtx, &ctx->callerCtx, ctx->callerPeer);
}

// ============================================================================
// Status / Send / Recv
// ============================================================================

extern "C" int phorm_coro_status(int64_t id) {
    CoroutineContext* ctx = phorm_coro_lookup(id);
    if (!ctx) {
        return static_cast<int>(ExecutableStatus::Dead);
    }
    return static_cast<int>(ctx->status);
}

extern "C" void phorm_coro_send(int64_t id, int64_t value, int64_t dropFn, int64_t boxed) {
    CoroutineContext* ctx = phorm_coro_lookup(id);
    if (!ctx) {
        phorm_drop_unreceived_message(value, dropFn, boxed != 0, "phorm_coro_send");
        throw std::runtime_error("Invalid coroutine handle for send");
    }
    // One pending message. A second send before the coroutine's recv is an error, and the
    // REJECTED message is dropped here (the sender already gave it up), so an actor that
    // dies of the error leaks nothing; the first message stays pending.
    if (ctx->hasSentValue) {
        phorm_drop_unreceived_message(value, dropFn, boxed != 0, "phorm_coro_send");
        throw std::runtime_error("send to a coroutine with a message already pending");
    }
    ctx->sentValue = value;
    ctx->sentDropFn = dropFn;
    ctx->sentBoxed = boxed != 0;
    ctx->hasSentValue = true;
}

extern "C" int64_t phorm_coro_recv() {
    CoroutineContext* ctx = g_currentCoro;
    if (!ctx) {
        throw std::runtime_error("recv called outside of coroutine");
    }
    if (!ctx->hasSentValue) {
        return 0;
    }
    int64_t val = ctx->sentValue;
    ctx->hasSentValue = false;
    return val;
}

// Records the suspend point a coroutine body is parked at. Called
// from IR drop-elaboration inserts immediately before every
// CORO_YIELD. Caller passes RBP explicitly because MSVC's frame-
// pointer omission makes `*(_AddressOfReturnAddress()-8)` unreliable
// (see phorm_actor_set_suspend for the full rationale).
extern "C" void phorm_coro_set_suspend(int32_t suspendId, void* rbp) {
    if (!g_currentCoro) return;
    g_currentCoro->currentSuspendId = suspendId;
    if (suspendId >= 0) {
        g_currentCoro->frameRbp = rbp;
    }
}

// ============================================================================
// Destroy
// ============================================================================

extern "C" void phorm_coro_destroy(int64_t selfAddr) {
    if (selfAddr == 0) return;
    int64_t id = *reinterpret_cast<int64_t*>(selfAddr);
    if (id == 0) return;

    // Claim the slot, move the context out, and only then run the teardown.
    // The teardown calls the body's frame destructor (can HW-fault) and
    // phorm_free (can throw the TRACK_ALLOCS diagnostic); on an actor/coro
    // fiber Mechanism B abandons the C++ stack. Claiming first makes the
    // moved-out ctx exclusively ours (concurrent lookups now fail the
    // generation compare == Dead), so the teardown is race-free -- and with
    // the registry lock-free there is no lock that any of it could strand.
    uint32_t slotIdx = static_cast<uint32_t>(static_cast<uint64_t>(id) & 0xFFFFFFFFu);
    uint32_t gen     = static_cast<uint32_t>(static_cast<uint64_t>(id) >> 32);
    CoroSlot* slot = nullptr;
    { CORO_PHASE(kPhDestroyClaim);
    if (slotIdx >= s_slotHighWater.load(std::memory_order_acquire)) return;
    slot = slotAt(slotIdx, false);
    if (!slot) return;
    if (slot->generation.load(std::memory_order_acquire) != gen) return;

    // Exactly one destroyer wins the transition out of Live, so a double
    // drop of the same handle tears down once.
    uint32_t expected = kSlotLive;
    if (!slot->state.compare_exchange_strong(expected, kSlotFree,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
        return;
    }
    }
    CoroutineContext ctx;
    { CORO_PHASE(kPhDestroyMoveOut);
    ctx = std::move(slot->ctx);
    releaseSlot(slotIdx, slot);
    }

    // --- unlocked teardown of the now-owned ctx ---
    // Per-suspend-point cleanup: if the body parked at a suspend op
    // before being destroyed, run its synthesized frame destructor
    // for the live slots at that point. Without this, locals owned
    // by the body (string, Array, owned struct handles) on the
    // fiber stack at the time of yield would leak when we free the
    // stack below. JIT mode only — interpreter destroy runs the same
    // per-frame cleanup on its own path (interpCoroDestroy interprets
    // __frame_dtor for the parked suspend before freeing the interp state).
    // currentSuspendId >= 0 (without checking status) is enough:
    //   * Created coros have currentSuspendId = -1 → skipped.
    //   * Naturally-completed coros hit the X86_RET clear which
    //     resets currentSuspendId to -1 → skipped.
    //   * Suspended coros have currentSuspendId at the yield → run.
    //   * Coros that crashed mid-body (caught by the coro-fiber SEH
    //     handler when running inside an actor) have status==Running
    //     but currentSuspendId at the most recent checkpoint → run.
    { CORO_PHASE(kPhDestroyFrameDtor);
    if (!ctx.interpState && ctx.currentSuspendId >= 0 &&
        ctx.frameRbp != nullptr) {
        uint32_t dtorFuncId = phorm_get_frame_dtor(ctx.bodyFuncId);
        void** jitTable = phorm_get_jit_dispatch_table();
        if (dtorFuncId != UINT32_MAX && jitTable) {
            void* dtorAddr = jitTable[dtorFuncId];
            if (dtorAddr) {
                using DtorFn = void(*)(int32_t, void*);
                auto* fn = reinterpret_cast<DtorFn>(dtorAddr);
                fn(ctx.currentSuspendId, ctx.frameRbp);
            }
        }
    }
    }
    // Interpreter mode: its destroy runs the body's frame destructor (interpCoroDestroy) and frees
    // the interpreter state. Before the env is dropped, as the JIT's frame destructor runs above:
    // a parked local may refer into the env.
    const bool interpreted = ctx.interpState != nullptr;   // cleared by its destroy
    { CORO_PHASE(kPhDestroyFrameDtor);
    if (interpreted) {
        auto* cbs = getRuntimeCallbacks();
        if (cbs && cbs->coroDestroyInterp) {
            cbs->coroDestroyInterp(&ctx);
        }
    }
    }
    // Destroy the env's owning slots (captures, or moved-in parameters) and free it,
    // through the routine closure destroy uses. After the frame destructor: the body
    // only borrows from the env, so its parked locals never refer to what this frees.
    { CORO_PHASE(kPhDestroyEnvFree);
    phorm_run_env_drop(ctx.environmentPtr, ctx.envDropFn, "phorm_coro_destroy");
    // A message sent and never received is still owned by the coroutine.
    if (ctx.hasSentValue) {
        phorm_drop_unreceived_message(ctx.sentValue, ctx.sentDropFn, ctx.sentBoxed, "phorm_coro_destroy");
    }
    }
    { CORO_PHASE(kPhDestroyStack);
    if (!interpreted) {
        // JIT mode: free VirtualAlloc'd stack
        releaseFiberStack(ctx.stackBase, &ctx);
        freeJitStack(ctx.stackBase, ctx.stackSize);
    }
    }
}

// ============================================================================
// Cleanup
// ============================================================================

// Shutdown only: no coroutine may be running, so this walks the slots without
// synchronising beyond the loads that read the table's extent.
void phorm_coro_cleanup() {
#ifdef PHORM_CORO_PROFILE
    reportCoroPhases();
#endif
    uint32_t highWater = s_slotHighWater.load(std::memory_order_acquire);
    for (uint32_t slotIdx = 0; slotIdx < highWater; ++slotIdx) {
        CoroSlot* slot = slotAt(slotIdx, false);
        if (!slot) continue;
        if (slot->state.load(std::memory_order_acquire) != kSlotLive) continue;
        // Through phorm_coro_destroy, not a copy of it: a separate teardown here skipped
        // the frame destructor and the env entirely, and a third free loop drifts.
        int64_t handle = static_cast<int64_t>(
            (static_cast<uint64_t>(slot->generation.load(std::memory_order_acquire)) << 32) |
            slotIdx);
        phorm_coro_destroy(reinterpret_cast<int64_t>(&handle));
    }

    // Release the chunks themselves and reset the table. Handles minted before
    // cleanup must not resolve afterwards: the high-water reset makes every one
    // of them fail the bounds check, and a reissued slot starts from a fresh
    // generation 1 in a newly constructed chunk.
    for (uint32_t chunkIdx = 0; chunkIdx < kMaxChunks; ++chunkIdx) {
        CoroSlot* chunk = s_chunks[chunkIdx].exchange(nullptr, std::memory_order_acq_rel);
        delete[] chunk;
    }
    s_slotHighWater.store(0, std::memory_order_release);
    s_freeHead.store(0, std::memory_order_release);
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif

// This file's helpers, named for leak-report call sites (runtime_helpers.h).
static const RuntimeSymbol kCoroutineRuntimeSymbols[] = {
    PHORM_RUNTIME_SYMBOL(phorm_coro_entry),
    PHORM_RUNTIME_SYMBOL(phorm_coro_create),
    PHORM_RUNTIME_SYMBOL(phorm_coro_resume),
    PHORM_RUNTIME_SYMBOL(phorm_coro_resume_marked),
    PHORM_RUNTIME_SYMBOL(phorm_coro_yield),
    PHORM_RUNTIME_SYMBOL(phorm_coro_status),
    PHORM_RUNTIME_SYMBOL(phorm_coro_send),
    PHORM_RUNTIME_SYMBOL(phorm_coro_recv),
    PHORM_RUNTIME_SYMBOL(phorm_coro_destroy),
    PHORM_RUNTIME_SYMBOL(phorm_coro_set_suspend),
};
static RuntimeSymbolList s_coroutineRuntimeSymbols(kCoroutineRuntimeSymbols,
                                                   std::size(kCoroutineRuntimeSymbols));

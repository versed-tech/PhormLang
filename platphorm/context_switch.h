#pragma once

// ============================================================================
// Context Switch — Shared infrastructure for coroutines and actors
// ============================================================================
//
// Provides the SwitchContext struct and context switch primitives used by
// both the coroutine and actor runtimes in both JIT and interpreter modes.
//
// JIT mode:    a frozen machine-code stub (context_switch_blob.gen.cpp) does real
//              register save/restore + stack switch.
// Interpreter: interpSaveContext/interpRestoreContext copy virtual CPU state.

#include <platphorm/phorm_asan.h>   // PHORM_ASAN_BUILD; the fiber-switch annotations

#include <cstdint>
#include <cstddef>

// ============================================================================
// SwitchContext — Full saved context for both JIT and interpreter modes
// ============================================================================
//
// Room for all 16 GPRs and 16 XMMs, plus RIP, MXCSR and the x87 CW. Two users:
//   - The phorm_context_switch stub saves and restores only the host ABI's
//     callee-saved set (Sys-V: RBX, RBP, R12-R15; Win64 adds RDI, RSI and
//     XMM6-15), RSP, RIP and the two control words: every way into a switch
//     is a call, and a preemption's volatile state is on the actor's stack,
//     put there by the register-preserving thunk (stubphorm/
//     context_switch_emit.cpp says why in full). Its other slots go unused.
//   - The interpreter keeps a suspended body's virtual registers in all 16 GPR
//     slots by its own copies (interpSaveContext / interpRestoreContext):
//     yield is not a CALL there, so every virtual register can be live.
//
// Layout matches the stub's offsets exactly.

struct alignas(16) SwitchContext {
    // All 16 GPRs in x64 index order (0-120)
    int64_t rax;      //   0
    int64_t rcx;      //   8
    int64_t rdx;      //  16
    int64_t rbx;      //  24
    int64_t rsp;      //  32
    int64_t rbp;      //  40
    int64_t rsi;      //  48
    int64_t rdi;      //  56
    int64_t r8;       //  64
    int64_t r9;       //  72
    int64_t r10;      //  80
    int64_t r11;      //  88
    int64_t r12;      //  96
    int64_t r13;      // 104
    int64_t r14;      // 112
    int64_t r15;      // 120
    int64_t rip;      // 128: resume address
    // 8 bytes implicit padding inserted by alignas(16) on xmm0
    // All 16 XMMs, full 128 bits, 16-byte aligned for movaps
    alignas(16) uint8_t xmm0[16];    // 144
    uint8_t xmm1[16];    // 160
    uint8_t xmm2[16];    // 176
    uint8_t xmm3[16];    // 192
    uint8_t xmm4[16];    // 208
    uint8_t xmm5[16];    // 224
    uint8_t xmm6[16];    // 240
    uint8_t xmm7[16];    // 256
    uint8_t xmm8[16];    // 272
    uint8_t xmm9[16];    // 288
    uint8_t xmm10[16];   // 304
    uint8_t xmm11[16];   // 320
    uint8_t xmm12[16];   // 336
    uint8_t xmm13[16];   // 352
    uint8_t xmm14[16];   // 368
    uint8_t xmm15[16];   // 384
    uint32_t mxcsr;   // 400: SSE control/status
    uint16_t x87cw;   // 404: x87 control word
};
static_assert(sizeof(SwitchContext) == 416, "SwitchContext must be 416 bytes");

// ============================================================================
// JIT Stack Allocation
// ============================================================================

// Allocate a real stack with guard page for JIT mode (VirtualAlloc/mmap).
// Stacks are pooled per-size-class (power-of-2); after warm-up, acquire
// is a lock-free Treiber-stack pop. Requested sizes are rounded up to
// the next power of 2.
uint8_t* allocateJitStack(size_t size);

// Free a JIT stack previously allocated by allocateJitStack. Returns
// the stack to its size-class pool rather than releasing the underlying
// pages, so the matching acquire is a fast pop.
void freeJitStack(uint8_t* stackBase, size_t stackSize);

// Free a JIT stack WITHOUT returning it to the pool -- release the underlying
// pages immediately. Used for a stack that OVERFLOWED: its PAGE_GUARD guard is
// spent (one-shot) and the overflow scribbled through the whole stack region
// (including any pool free-list bookkeeping stored there), so it must never be
// reused. The next actor of that size class mints a fresh, virgin-guard stack.
void freeJitStackUnpooled(uint8_t* stackBase, size_t stackSize);

// Drain every per-size-class pool and release all underlying pages.
// Call after the last possible concurrent acquire/release (i.e. after
// worker threads have been joined) — typically from
// ActorRuntime::stop(). Idempotent.
void drainJitStackPools();

// Get the system page size.
size_t getPageSize();

// The stack-limit slot's value for a fiber stack allocated at `stackBase` (allocateJitStack):
// its guard page plus the danger margin the preemption check keeps (stack_danger.h). An
// actor's or a coroutine's.
uintptr_t phormFiberStackLimit(const uint8_t* stackBase);

// ============================================================================
// Context Switch Stub (JIT mode)
// ============================================================================

// Function pointer type for the compiled context switch stub.
using ContextSwitchFn = void(*)(SwitchContext*, SwitchContext*);

#ifdef __cplusplus
extern "C" {
#endif

// The stub is frozen at build time (stubphorm encodes it with inphorm into
// context_switch_blob.gen.cpp) and installed at static initialization, so there
// is nothing to emit. Returns true if a stub is installed. Idempotent.
bool phorm_context_switch_init();

// Install a different, pre-assembled context switch stub in place of the frozen one.
bool phorm_context_switch_init_precompiled(void* code);

// Perform a context switch: save state to `from`, restore state from `to`.
// JIT mode only -- calls the frozen stub.
void phorm_context_switch(SwitchContext* from, SwitchContext* to);

#ifdef __cplusplus
}
#endif

// ============================================================================
// ASan Fiber Switch Wrappers
// ============================================================================
//
// ASan tracks the current thread's stack range in TLS. Our context switches
// jump to a different stack (the fiber); without telling ASan, its view of
// "active stack" stays pinned to the original thread stack. The next time
// an ASan-instrumented helper computes the stack range — either to validate
// a stack-buffer-overflow access or to handle a no-return point — it sees
// nonsense bounds (RSP outside tracked range, often as a huge negative size)
// and either reports a false positive or aborts with a "stack type" warning.
//
// __sanitizer_start_switch_fiber / __sanitizer_finish_switch_fiber are the
// ASan-runtime API for telling ASan about fiber transitions. Each switch
// site wraps its phorm_context_switch with a paired start/finish so ASan's
// per-thread tracking follows our actual execution stack.
//
// Two variants:
//   - phorm_context_switch_paired: round-trip switch. Caller will eventually
//     resume on the same frame after the destination fiber yields back to it.
//     start writes a fake-stack-save slot on the caller's stack; finish reads
//     it after we resume. dest_bottom/dest_size describe the destination
//     fiber's stack range (NULL/0 = "back to original thread stack").
//   - phorm_context_switch_oneway: permanent switch — caller never resumes
//     (e.g. the SEH-swallow path stamping ExitReason and bouncing to worker).
//     Passes NULL for the fake-stack-save slot, signalling ASan no symmetric
//     finish is coming.
//
// Both expand to a plain phorm_context_switch in non-ASan builds. Zero
// runtime cost when ASan is off.

inline void phorm_context_switch_paired(SwitchContext* from, SwitchContext* to,
                                         const void* dest_bottom,
                                         size_t dest_size) {
#ifdef PHORM_ASAN_BUILD
    void* fss = nullptr;
    __sanitizer_start_switch_fiber(&fss, dest_bottom, dest_size);
    phorm_context_switch(from, to);
    __sanitizer_finish_switch_fiber(fss, nullptr, nullptr);
#else
    (void)dest_bottom; (void)dest_size;
    phorm_context_switch(from, to);
#endif
}

inline void phorm_context_switch_oneway(SwitchContext* from, SwitchContext* to,
                                         const void* dest_bottom,
                                         size_t dest_size) {
#ifdef PHORM_ASAN_BUILD
    __sanitizer_start_switch_fiber(nullptr, dest_bottom, dest_size);
#else
    (void)dest_bottom; (void)dest_size;
#endif
    phorm_context_switch(from, to);
}

// Holds the peer (caller) stack range observed at fiber entry. Pass to
// the next phorm_context_switch_paired/oneway when switching back to that
// peer so ASan's per-thread tracking restores the original stack range
// instead of being clobbered by NULL/0.
//
// Only defined under ASan — non-ASan builds don't store this and the
// fiber-entry helper is a no-op.
#ifdef PHORM_ASAN_BUILD
struct PeerStack {
    const void* bottom;
    size_t size;
};

// Called at the very top of a fiber-entry trampoline (e.g. phorm_actor_entry,
// phorm_coro_entry) to acknowledge first-time arrival on this fiber's stack.
// The thread-local stack_switching_ flag was set by the source's
// __sanitizer_start_switch_fiber; this finish clears it. The peer's stack
// range is captured into `peer` so later switches back to that peer can
// pass it as the destination range — without it, ASan's stack_bottom_/
// stack_top_ get overwritten to 0 on the return switch and subsequent
// __asan_handle_no_return calls warn "stack type: default; size: huge
// negative" and may report false-positive overflows.
inline void phorm_fiber_entry_finish(PeerStack* peer) {
    const void* peer_bottom = nullptr;
    size_t peer_size = 0;
    __sanitizer_finish_switch_fiber(nullptr, &peer_bottom, &peer_size);
    if (peer) { peer->bottom = peer_bottom; peer->size = peer_size; }
}

// Same as phorm_context_switch_paired but, on resume, updates `peer`
// with the source-side stack range that __sanitizer_finish_switch_fiber
// observes. Use at the actor/coro side: on first call the cached peer
// may be stale (the actor migrated to a different worker thread); the
// finish's bottom_old/size_old outputs are the *current* peer's range,
// which we capture so the next switch back targets the right stack.
inline void phorm_context_switch_paired_update_peer(
        SwitchContext* from, SwitchContext* to,
        PeerStack* peer) {
    void* fss = nullptr;
    __sanitizer_start_switch_fiber(&fss, peer->bottom, peer->size);
    phorm_context_switch(from, to);
    const void* new_bottom = nullptr;
    size_t new_size = 0;
    __sanitizer_finish_switch_fiber(fss, &new_bottom, &new_size);
    peer->bottom = new_bottom;
    peer->size = new_size;
}
#else
// No-op stub — non-ASan builds need no fiber-entry tracking.
inline void phorm_fiber_entry_finish() {}
#endif

// Convenience accessors for a stored PeerStack — under ASan they read the
// captured worker/caller stack range; otherwise they expand to NULL,0
// arguments that the wrappers ignore. Use as the last two args to
// phorm_context_switch_paired/oneway when switching back to a peer whose
// range was captured at fiber entry.
#ifdef PHORM_ASAN_BUILD
#  define PHORM_PEER_BOTTOM(peer) ((peer).bottom)
#  define PHORM_PEER_SIZE(peer)   ((peer).size)
#else
#  define PHORM_PEER_BOTTOM(peer) (nullptr)
#  define PHORM_PEER_SIZE(peer)   ((size_t)0)
#endif

// Macro form: paired switch from a fiber back to its peer (worker /
// caller). Under ASan it routes through phorm_context_switch_paired_
// update_peer so the cached PeerStack is refreshed each round trip
// (handles work-stealing where a different worker may resume the
// fiber). Non-ASan: plain context switch. The peer arg is the
// fiber's stored PeerStack (lvalue).
#ifdef PHORM_ASAN_BUILD
#  define PHORM_PAIRED_TO_PEER(from, to, peer) \
        phorm_context_switch_paired_update_peer((from), (to), &(peer))
#else
#  define PHORM_PAIRED_TO_PEER(from, to, peer) \
        phorm_context_switch((from), (to))
#endif

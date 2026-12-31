// The fiber half of the fault handler: a hardware fault, or a C++ throw, on an actor or
// coroutine fiber ends that actor or coroutine (Mechanism B) instead of the process. It plugs
// into the crash reporter's handler (crash_report.cpp) as a hook, installed with the first fiber
// stack, so an image that never makes one links none of this.

#include <platphorm/fiber_seh.h>

#include <platphorm/actor_runtime.h>
#include <platphorm/context_switch.h>
#include <platphorm/coroutine_runtime.h>
#include <platphorm/fault_guard.h>       // unwindFrameCatchingFault
#include <platphorm/fiber_lock_audit.h>
#include <platphorm/image_run.h>         // phorm_register_throw_cleanup
#include <platphorm/phorm_asan.h>        // PHORM_ASAN_UNPOISON
#include <platphorm/runtime_flags.h>     // kAvTrace

#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <exception>     // std::exception, whose what() a fiber's C++ throw reports
#include <typeinfo>      // typeid: the thrown object's std::exception base

#ifdef _WIN32
#include <windows.h>
#if !defined(_MSC_VER)
#include <cstddef>       // offsetof: the Itanium ABI exception header around a MinGW throw
#include <unwind.h>      // _Unwind_Exception
#endif
#else
#include <signal.h>      // siginfo_t
#include <ucontext.h>    // ucontext_t + mcontext gregs (REG_RIP, ...)
#include <unistd.h>      // sysconf
#endif

namespace fiber_seh {

// ============================================================================
// Mechanism B trampolines (SHARED — Windows + POSIX)
// ============================================================================
// The fault handler (Windows VEH or POSIX signal handler) rewrites the faulting
// fiber's RIP to one of these and resumes it. Execution arrives here as NORMAL
// fiber code with NO exception/signal in flight: run the Phorm frame_dtor, then
// the final oneway switch back to the worker/resumer. Needs no stack-unwind info
// because nothing walks the stack.

// Which SwitchContext the trampoline should save FROM (actor vs coro). Set by the
// fault handler immediately before it resumes the fiber; read once here.
static thread_local SwitchContext* t_faultFromCtx = nullptr;

// Normal fiber code: the handler resumed here after redirecting RIP.
// No exception is in flight. Run frame_dtor, then final oneway to worker.
extern "C" void fiber_fault_return() {
    ActorState* state = g_currentActorState;
    SwitchContext* from = t_faultFromCtx;
    t_faultFromCtx = nullptr;

    if (!state || state->canary != ActorState::CANARY || !from) {
        std::abort();
    }

    // Mechanism B is about to abandon the C++ stack: any C++ lock still held on
    // this fiber will never unlock. Report + count it (the stranded-lock /
    // dump_allocs-deadlock class). No-op unless PHORM_FIBER_LOCK_AUDIT (ASan
    // gate). Runs BEFORE the frame_dtor, whose own trackFree/-alloc may
    // acquire+release instrumented locks (balanced, so they don't false-flag).
    PHORM_FIBER_AUDIT_CHECKPOINT("fiber_fault_return");

    phorm_actor_invoke_frame_dtor(state);

    // Dying fiber: oneway (ASan start with fake_stack_save=nullptr).
    // Worker's enter path finishes with nullptr when it sees completed.
    actorSwitchOutCheck(state, "death by a fault");
    phorm_context_switch_oneway(from, &state->workerCtx,
                                 PHORM_PEER_BOTTOM(state->workerPeer),
                                 PHORM_PEER_SIZE(state->workerPeer));
    std::abort();  // never returns
}

// Coroutine counterpart of fiber_fault_return: a STANDALONE (not-in-an-actor)
// JIT coroutine faulted and was redirected here. C++ EH cannot unwind the JIT
// body frames to reach phorm_coro_entry's catch (the Mechanism-A limit), so the
// coro is abandoned via Mechanism B just like an actor — but it returns to its
// RESUMER (callerCtx), not a worker, so phorm_coro_resume comes back with the
// coro dead. Runs the coro's Phorm frame_dtor (C++ RAII on the fiber is gone).
extern "C" void coro_fault_return() {
    CoroutineContext* ctx = g_currentCoro;
    SwitchContext* from = t_faultFromCtx;
    t_faultFromCtx = nullptr;

    if (!ctx || !from) {
        std::abort();
    }

    // Same stranded-C++-lock audit as the actor path: nothing must be held now.
    PHORM_FIBER_AUDIT_CHECKPOINT("coro_fault_return");

    phorm_coro_invoke_frame_dtor(ctx);

    // Oneway back to the resumer — mirrors phorm_coro_entry's normal-completion
    // switch. resume sees status==Dead (stamped in the redirect) and finishes.
    phorm_context_switch_oneway(from, &ctx->callerCtx,
                                 PHORM_PEER_BOTTOM(ctx->callerPeer),
                                 PHORM_PEER_SIZE(ctx->callerPeer));
    std::abort();  // never returns
}

// Whether this thread is running a live JIT actor on a fiber stack of its own -- the
// precondition for a fault to be recognized as that fiber's.
static bool currentActorOwnsFiberStack() {
    return g_currentActorState &&
           g_currentActorState->canary == ActorState::CANARY &&
           !g_currentActorState->interpState &&
           g_currentActorState->stackBase &&
           g_currentActorState->stackSize != 0;
}

// The same for a JIT coroutine.
static bool currentCoroOwnsFiberStack() {
    return g_currentCoro &&
           !g_currentCoro->interpState &&
           g_currentCoro->stackBase &&
           g_currentCoro->stackSize != 0;
}

bool onPhormFiber() {
    return currentActorOwnsFiberStack() || currentCoroOwnsFiberStack();
}

#ifdef _WIN32

// One frame of a guarded walk of a FAULT context.
struct FaultFrame {
    DWORD64 rip;
    DWORD64 rsp;
    bool    hasRuntimeFunction;   // false = leaf, or no unwind data (the walk stops)
};

// Walk a faulting CONTEXT frame by frame with RtlVirtualUnwind, guarded, and
// report what was reached. Extracted so the [CRASH] report and the FIBER-FAULT
// trace share ONE walk: a fiber fault is silent by design, so without the walk it
// has a faulting RIP and no way to say who called it -- which is the half that
// names the bug. Two renderings of the same walk would also be two chances for the
// crash log and the trace log to disagree about the same stack.
//
// Returns the number of frames filled. *faultedAt gets the index whose own
// unwind data faulted (the offending frame), or -1.
static int walkFaultContext(const CONTEXT& start, FaultFrame* out, int maxFrames,
                            int* faultedAt) {
    *faultedAt = -1;
    CONTEXT uc = start;
    int n = 0;
    while (n < maxFrames) {
        DWORD64 imageBase = 0;
        PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(uc.Rip, &imageBase, nullptr);
        out[n].rip = uc.Rip;
        out[n].rsp = uc.Rsp;
        out[n].hasRuntimeFunction = (rf != nullptr);
        ++n;
        // Leaf convention puts the return address at [RSP]; reading it can fault
        // if RSP is wrong, and that would itself be the finding -- so stop here
        // rather than guess.
        if (!rf) break;
        if (!unwindFrameCatchingFault(&uc, rf, imageBase)) {
            *faultedAt = n - 1;
            break;
        }
        if (uc.Rip == 0) break;
    }
    return n;
}

static size_t getPageSize() {
    // Cached for the same reason as context_switch.cpp's: constant for the
    // process, and GetSystemInfo is ~900 cycles.
    static const size_t kPageSize = []() -> size_t {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return si.dwPageSize;
    }();
    return kPageSize;
}

// ============================================================================
// Fiber-range checks
// ============================================================================

static bool faultingOnActorFiber() {
    if (!currentActorOwnsFiberStack()) return false;
    volatile char dummy;
    uintptr_t rsp = reinterpret_cast<uintptr_t>(&dummy);
    uintptr_t base = reinterpret_cast<uintptr_t>(g_currentActorState->stackBase);
    uintptr_t fiberEnd = base + getPageSize() + g_currentActorState->stackSize;
    // Lower bound is `base` (the guard-page start), NOT base+pageSize: on a stack
    // OVERFLOW rsp has descended into the PAGE_NOACCESS guard page, so requiring
    // rsp past the guard would miss exactly the overflow case -- the handler would
    // then decline to redirect and the AV would escape to a hard crash. The guard
    // page belongs to this fiber alone, so rsp in [base, fiberEnd) uniquely means
    // "this fiber", overflow included.
    return rsp >= base && rsp < fiberEnd;
}

static bool faultingOnCoroutineFiber() {
    if (!currentCoroOwnsFiberStack()) return false;
    volatile char dummy;
    uintptr_t rsp = reinterpret_cast<uintptr_t>(&dummy);
    uintptr_t base = reinterpret_cast<uintptr_t>(g_currentCoro->stackBase);
    uintptr_t fiberEnd = base + getPageSize() + g_currentCoro->stackSize;
    // Include the guard page (lower bound = base); see faultingOnActorFiber.
    return rsp >= base && rsp < fiberEnd;
}

// ============================================================================
// Fault-cause classification
// ============================================================================

// True when this fault is a stack overflow of the fiber whose guard page starts
// at `stackBase`: the OS EXCEPTION_STACK_OVERFLOW code, OR -- the usual case for
// a manually VirtualProtect'd PAGE_NOACCESS fiber guard -- an access violation
// whose fault address lands in that guard page. (Windows only raises
// EXCEPTION_STACK_OVERFLOW for the *thread* stack's own guard; a fiber's manual
// guard surfaces as a plain access violation, so the address test below is what
// actually catches fiber overflow.)
#ifndef STATUS_GUARD_PAGE_VIOLATION
#define STATUS_GUARD_PAGE_VIOLATION ((DWORD)0x80000001L)
#endif

static bool isFiberStackOverflow(EXCEPTION_POINTERS* ep, void* stackBase) {
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_STACK_OVERFLOW) return true;
    // The fiber guard page is PAGE_GUARD, so an overflow surfaces as a
    // STATUS_GUARD_PAGE_VIOLATION (kernel also clears the guard bit, which is what
    // lets us run here at all). A plain access violation into that page is the
    // same condition once the guard has already been spent. Either way: fault
    // address inside [stackBase, stackBase+pageSize) == this fiber overflowed.
    if ((code == STATUS_GUARD_PAGE_VIOLATION || code == EXCEPTION_ACCESS_VIOLATION) &&
        ep->ExceptionRecord->NumberParameters >= 2 && stackBase) {
        uintptr_t fault = (uintptr_t)ep->ExceptionRecord->ExceptionInformation[1];
        uintptr_t base = (uintptr_t)stackBase;
        return fault >= base && fault < base + getPageSize();
    }
    return false;
}

static ExitReason classifyActorFault(EXCEPTION_POINTERS* ep, ActorState* state) {
    if (isFiberStackOverflow(ep, state->stackBase)) return ExitReason::StackOverflow;
    return ExitReason::Exception;
}

#ifndef EXCEPTION_MICROSOFT_CPP
#define EXCEPTION_MICROSOFT_CPP 0xE06D7363
#endif
// The code a C++ throw raises under MinGW, where libgcc's unwinder throws through
// RaiseException: STATUS_GCC_THROW ("GCC " with the first byte 0x20).
constexpr DWORD kGccCppThrow = 0x20474343;

// Whether an exception is a C++ throw, in the ABI this runtime was compiled for.
static inline bool isCppThrowCode(DWORD code) {
#if defined(_MSC_VER)
    return code == EXCEPTION_MICROSOFT_CPP;
#else
    return code == kGccCppThrow;
#endif
}

// Copy what() of a thrown std::exception into `out`, truncated to fit.
static void copyWhat(const std::exception* e, char* out, size_t outLen) {
    const char* what = e->what();
    size_t n = 0;
    for (; what && what[n] && n + 1 < outLen; ++n) out[n] = what[n];
    out[n] = '\0';
}

#if defined(_MSC_VER)
// The x64 MSVC throw metadata a C++ throw's exception record points at: ExceptionInformation
// [1] the thrown object, [2] its ThrowInfo, [3] the image base every RVA below is relative to.
struct MsvcThrowInfo {
    uint32_t attributes;
    int32_t unwindRva;
    int32_t forwardCompatRva;
    int32_t catchableTypeArrayRva;
};
struct MsvcCatchableTypeArray {
    int32_t count;
    int32_t typeRvas[1];
};
struct MsvcCatchableType {
    uint32_t properties;
    int32_t typeDescriptorRva;
    int32_t mdisp;   // offset of this base within the thrown object
    int32_t pdisp;   // -1 unless the base is virtual
    int32_t vdisp;
    int32_t sizeOrOffset;
    int32_t copyFunctionRva;
};
struct MsvcTypeDescriptor {
    const void* vftable;
    void* spare;
    char name[1];
};

// Copy what() of a thrown std::exception into `out`, from a C++ throw's exception record,
// without unwinding or allocating: the record names every type the object can be caught as,
// so a non-virtual std::exception base is found by its decorated name. False when the object
// is not a std::exception.
static bool copyThrownWhat(const EXCEPTION_RECORD* er, char* out, size_t outLen) {
    if (er->NumberParameters < 4) return false;
    const char* object = reinterpret_cast<const char*>(er->ExceptionInformation[1]);
    const auto* info = reinterpret_cast<const MsvcThrowInfo*>(er->ExceptionInformation[2]);
    const char* image = reinterpret_cast<const char*>(er->ExceptionInformation[3]);
    if (!object || !info || !image) return false;
    const auto* types =
        reinterpret_cast<const MsvcCatchableTypeArray*>(image + info->catchableTypeArrayRva);
    const char* wanted = typeid(std::exception).raw_name();
    for (int32_t i = 0; i < types->count; ++i) {
        const auto* ct = reinterpret_cast<const MsvcCatchableType*>(image + types->typeRvas[i]);
        const auto* td = reinterpret_cast<const MsvcTypeDescriptor*>(image + ct->typeDescriptorRva);
        if (ct->pdisp != -1 || std::strcmp(td->name, wanted) != 0) continue;
        copyWhat(reinterpret_cast<const std::exception*>(object + ct->mdisp), out, outLen);
        return true;
    }
    return false;
}
#else
// MinGW: a C++ throw is libgcc's. Its record's one parameter is the _Unwind_Exception, the last
// member of the Itanium C++ ABI's __cxa_exception header (libstdc++'s unwind-cxx.h), which starts
// with the thrown object's type; the object follows the header.
struct GccCxaException {
    std::type_info* exceptionType;
    void (*exceptionDestructor)(void*);
    void (*unexpectedHandler)();
    void (*terminateHandler)();
    void* nextException;
    int handlerCount;
    int handlerSwitchValue;
    const unsigned char* actionRecord;
    const unsigned char* languageSpecificData;
    _Unwind_Ptr catchTemp;
    void* adjustedPtr;
    _Unwind_Exception unwindHeader;
};
// "GNUCC++\0", a primary exception. A rethrown exception_ptr's ("GNUCC++\1") header is a
// different struct, and is not decoded.
constexpr uint64_t kGccPrimaryException = 0x474E5543432B2B00ull;

// Copy what() of a thrown std::exception into `out`, from the throw's exception record, without
// unwinding or allocating: the catch type std::exception is asked whether it takes the thrown
// type, as a handler would be, which also adjusts the pointer to the base. False when the object
// is not a std::exception.
static bool copyThrownWhat(const EXCEPTION_RECORD* er, char* out, size_t outLen) {
    if (er->NumberParameters < 1) return false;
    auto* ue = reinterpret_cast<_Unwind_Exception*>(er->ExceptionInformation[0]);
    if (!ue || ue->exception_class != kGccPrimaryException) return false;
    const auto* header = reinterpret_cast<const GccCxaException*>(
        reinterpret_cast<const char*>(ue) - offsetof(GccCxaException, unwindHeader));
    void* object = ue + 1;
    if (!header->exceptionType ||
        !typeid(std::exception).__do_catch(header->exceptionType, &object, 1))
        return false;
    copyWhat(static_cast<const std::exception*>(object), out, outLen);
    return true;
}
#endif

// ============================================================================
// Mechanism B — redirect RIP (Windows VEH). The fiber_fault_return /
// coro_fault_return trampolines the redirect targets are defined once, shared,
// at the top of this file.
// ============================================================================

// Point the faulting register context at a fiber-return trampoline as if it had
// been CALL'd: park RSP off the guard page on stack overflow, 16-byte align with
// a fake return slot (Win64 prologue expects RSP % 16 == 8), set Rip, and clear
// NONCONTINUABLE so EXCEPTION_CONTINUE_EXECUTION is accepted (Mechanism B
// abandons the throw object with the dying fiber — C++ EH never starts). Shared
// by the actor and coroutine redirects.
static void parkFiberRip(EXCEPTION_POINTERS* ep, void* stackTop, void* returnFn,
                         bool overflow) {
    CONTEXT* ctx = ep->ContextRecord;

    // On overflow rsp is down in (or past) the exhausted guard page, so the
    // fiber_fault_return trampoline -- which runs the frame_dtor and one more
    // context switch -- can't run where the fault left rsp: it would re-fault
    // immediately. Re-park rsp high, near stackTop, giving the trampoline the
    // full fiber to run in. `overflow` covers BOTH an EXCEPTION_STACK_OVERFLOW
    // and a guard-page access violation (the fiber-guard case); keying off the
    // raw code alone would miss the latter and leave rsp in the guard -> hard crash.
    if (overflow && stackTop) {
        uintptr_t sp = reinterpret_cast<uintptr_t>(stackTop);
        sp &= ~static_cast<uintptr_t>(15);
        sp -= 128;
        ctx->Rsp = static_cast<DWORD64>(sp);
    }
    {
        uintptr_t sp = static_cast<uintptr_t>(ctx->Rsp);
        sp &= ~static_cast<uintptr_t>(15);
        sp -= 8;
        *reinterpret_cast<uint64_t*>(sp) = 0;  // no return — abort if used
        ctx->Rsp = static_cast<DWORD64>(sp);
    }
    ctx->Rip = reinterpret_cast<DWORD64>(returnFn);
    ep->ExceptionRecord->ExceptionFlags &= ~EXCEPTION_NONCONTINUABLE;
}

// Stamp actor death + rewrite Rip to fiber_fault_return. Does NOT switch.
static LONG redirectFiberToFaultReturn(EXCEPTION_POINTERS* ep,
                                       ActorState* state,
                                       SwitchContext* fromCtx) {
    state->exitReason = classifyActorFault(ep, state);
    // A C++ throw is not a fault: its message is the report, and its RIP is RaiseException.
    if (isCppThrowCode(ep->ExceptionRecord->ExceptionCode)) {
        copyThrownWhat(ep->ExceptionRecord, state->thrownWhat, sizeof(state->thrownWhat));
    } else {
        state->faultCode = ep->ExceptionRecord->ExceptionCode;
        state->faultRip = reinterpret_cast<void*>(ep->ContextRecord->Rip);
    }
    state->completed = true;
    if (state->runtimeActor) {
        state->runtimeActor->status.store(ActorStatus::Dead);
    }
    // NAME THE FAULT. A fiber fault is otherwise SILENT by design (RIP is rewritten
    // and the fiber resumed, so none of the reporting paths below run), which makes
    // an actor that dies here indistinguishable from one that returned -- the
    // symptom surfaces later, somewhere else, as whatever the abandoned frame
    // causes. For a stack OVERFLOW especially, the faulting RIP is the only thing
    // that says which call ran out of room; `exitReason` alone says it happened.
    //
    // ONLY WHEN THE TRACE IS ON, and never through DbgHelp: this runs on the faulting
    // fiber's own stack. Building these strings unconditionally would put DbgHelp's
    // first symbol load on a 16 KB actor stack at every actor death (a panic, a
    // rejected send): it runs into the guard page and the process dies later with no
    // report.
    if (actorTraceEnabled()) {
        char sym[MAX_PATH + 32];
        formatModuleOffsetNoDbghelp(reinterpret_cast<void*>(ep->ContextRecord->Rip),
                                    sym, sizeof(sym));
        const char* base = reinterpret_cast<const char*>(state->stackBase);
        const char* top  = reinterpret_cast<const char*>(state->stackTop);
        const char* sp   = reinterpret_cast<const char*>(ep->ContextRecord->Rsp);
        actorTrace("FIBER_FAULT reason=%d code=0x%08lX rip=%s rsp=%p used=%lld of %lld",
                   (int)state->exitReason,
                   (unsigned long)ep->ExceptionRecord->ExceptionCode, sym, (void*)sp,
                   (top && sp) ? (long long)(top - sp) : 0LL,
                   (top && base) ? (long long)(top - base) : 0LL);
        // For an ACCESS VIOLATION the faulting ADDRESS is the whole diagnosis and
        // the line above does not carry it: null vs a small offset off null vs a
        // 0xCD/0xCC poison pattern vs a wild pointer vs one page below the stack
        // base (a guard hit) are five different bugs that look identical from the
        // code address alone. Windows puts the access type in
        // ExceptionInformation[0] and the address in [1].
        const EXCEPTION_RECORD* er = ep->ExceptionRecord;
        if (er->ExceptionCode == EXCEPTION_ACCESS_VIOLATION &&
            er->NumberParameters >= 2) {
            const ULONG_PTR kind = er->ExceptionInformation[0];
            const char* what = (kind == 0) ? "read"
                             : (kind == 1) ? "write"
                             : (kind == 8) ? "execute" : "?";
            const char* at = reinterpret_cast<const char*>(er->ExceptionInformation[1]);
            const char* where = "elsewhere";
            if (base && top) {
                if (at >= base && at < top)             where = "INSIDE this fiber stack";
                else if (at >= base - getPageSize() && at < base)
                                                        where = "GUARD PAGE of this fiber";
            }
            char atSym[MAX_PATH + 32];
            formatModuleOffsetNoDbghelp(const_cast<char*>(at), atSym, sizeof(atSym));
            actorTrace("FIBER_FAULT   %s at %p (%s) [%s]", what, (void*)at, where, atSym);
            // An access address of exactly -1 is not an address: Windows reports
            // a #GP that way, because a #GP has no faulting address. On x64 the
            // two causes are an UNALIGNED 16-byte SSE access (movdqa/movaps) and
            // a NON-CANONICAL pointer -- so the useful follow-up is the frame
            // registers' alignment and canonicality, not the address.
            if (reinterpret_cast<uintptr_t>(at) == ~static_cast<uintptr_t>(0)) {
                const uintptr_t rsp = (uintptr_t)ep->ContextRecord->Rsp;
                const uintptr_t rbp = (uintptr_t)ep->ContextRecord->Rbp;
                auto canonical = [](uintptr_t p) {
                    const uintptr_t hi = p >> 47;
                    return hi == 0 || hi == 0x1FFFF;
                };
                actorTrace("FIBER_FAULT   #GP (no address): rsp=%p &15=%llu %s | "
                           "rbp=%p &15=%llu %s",
                           (void*)rsp, (unsigned long long)(rsp & 15),
                           canonical(rsp) ? "canonical" : "NON-CANONICAL",
                           (void*)rbp, (unsigned long long)(rbp & 15),
                           canonical(rbp) ? "canonical" : "NON-CANONICAL");
            }
        }
        // WHO CALLED THE FAULTING CODE. Mechanism B rewrites Rip and resumes, so
        // none of the [CRASH] reporting runs for this fault -- a faulting address
        // with no caller chain is what made this class of bug take days.
        {
            FaultFrame frames[16];
            int faultedAt = -1;
            const int n = walkFaultContext(*ep->ContextRecord, frames,
                                           (int)(sizeof(frames) / sizeof(frames[0])),
                                           &faultedAt);
            for (int i = 0; i < n; ++i) {
                char fsym[MAX_PATH + 32];
                formatModuleOffsetNoDbghelp(reinterpret_cast<void*>(frames[i].rip),
                                            fsym, sizeof(fsym));
                actorTrace("FIBER_FAULT   [%02d] rip=%016llX rsp=%016llX %s%s",
                           i, (unsigned long long)frames[i].rip,
                           (unsigned long long)frames[i].rsp, fsym,
                           frames[i].hasRuntimeFunction ? "" : "  (leaf / no unwind data)");
            }
            if (faultedAt >= 0) {
                actorTrace("FIBER_FAULT   frame %d's own unwind data FAULTED", faultedAt);
            }
        }
    }
    t_faultFromCtx = fromCtx;
    parkFiberRip(ep, state->stackTop, reinterpret_cast<void*>(&fiber_fault_return),
                 state->exitReason == ExitReason::StackOverflow);
    return EXCEPTION_CONTINUE_EXECUTION;
}

// Stamp coroutine death + rewrite Rip to coro_fault_return. Does NOT switch.
// For a STANDALONE JIT coroutine (no enclosing actor): abandon the fiber and
// return to the resumer via coro_fault_return.
static LONG redirectCoroToFaultReturn(EXCEPTION_POINTERS* ep,
                                      CoroutineContext* ctx) {
    ctx->status = ExecutableStatus::Dead;
    t_faultFromCtx = &ctx->coroCtx;
    parkFiberRip(ep, ctx->stackTop, reinterpret_cast<void*>(&coro_fault_return),
                 isFiberStackOverflow(ep, ctx->stackBase));
    return EXCEPTION_CONTINUE_EXECUTION;
}


// ============================================================================
// The fiber half of the handler (crash_report.cpp asks it first)
// ============================================================================

static bool g_avTrace = false;   // --flag av-trace, set by install()

static FiberFault fiberFault(void* exceptionPointers) {
    EXCEPTION_POINTERS* ep = static_cast<EXCEPTION_POINTERS*>(exceptionPointers);
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    // --flag av-trace: every AV with the state the redirect branches below decide on,
    // raw to the stderr handle (no CRT stream, which may be torn down at exit).
    if (g_avTrace && code == EXCEPTION_ACCESS_VIOLATION) {
        char sym[MAX_PATH + 32];
        formatModuleOffsetNoDbghelp(reinterpret_cast<void*>(ep->ContextRecord->Rip), sym,
                                    sizeof(sym));
        char line[512];
        int n = std::snprintf(line, sizeof(line),
            "[AV-TRACE] tid=%lu rip=%s actorState=%p canary=%d exitReason=%d "
            "onActorFiber=%d coro=%p onCoroFiber=%d depth=%ld\n",
            GetCurrentThreadId(), sym, (void*)g_currentActorState,
            g_currentActorState ? (int)(g_currentActorState->canary == ActorState::CANARY) : -1,
            g_currentActorState ? (int)g_currentActorState->exitReason : -1,
            (int)faultingOnActorFiber(), (void*)g_currentCoro,
            (int)faultingOnCoroutineFiber(), (long)crashReportDepth());
        DWORD w = 0;
        WriteFile(GetStdHandle(STD_ERROR_HANDLE), line, static_cast<DWORD>(n), &w, nullptr);
    }

    // HW faults always (the reporter's own test). C++ throws (0xE06D7363) only on a fiber we own.
    if (!isHardwareFault(code) &&
        !(isCppThrowCode(code) && (faultingOnActorFiber() || faultingOnCoroutineFiber())))
        return FiberFault::NotFiber;

    // Coro fiber inside an actor — redirect coro→worker (skip actor).
    if (g_currentActorState &&
        g_currentActorState->canary == ActorState::CANARY &&
        g_currentActorState->exitReason == ExitReason::Unknown &&
        faultingOnCoroutineFiber()) {
        redirectFiberToFaultReturn(ep, g_currentActorState, &g_currentCoro->coroCtx);
        return FiberFault::Redirected;
    }

    // Actor fiber — redirect actor→worker.
    if (g_currentActorState &&
        g_currentActorState->canary == ActorState::CANARY &&
        g_currentActorState->exitReason == ExitReason::Unknown &&
        faultingOnActorFiber()) {
        redirectFiberToFaultReturn(ep, g_currentActorState, &g_currentActorState->actorCtx);
        return FiberFault::Redirected;
    }

    // Standalone coro fiber (no enclosing actor) — redirect coro→resumer. A JIT
    // coro body's C++ throw cannot unwind to phorm_coro_entry's catch (JIT frames
    // have no EH .pdata), so abandon the fiber via Mechanism B and return to the
    // resumer, exactly as an actor returns to its worker. Interp coros are
    // excluded by faultingOnCoroutineFiber (their C++ EH catch works).
    if (!g_currentActorState && g_currentCoro &&
        g_currentCoro->status != ExecutableStatus::Dead &&
        faultingOnCoroutineFiber()) {
        redirectCoroToFaultReturn(ep, g_currentCoro);
        return FiberFault::Redirected;
    }

    return FiberFault::Report;
}

#else  // !_WIN32

// ============================================================================
// Mechanism B (POSIX / Linux) — redirect the faulting fiber's ucontext
// ============================================================================
// The Linux counterpart of the Windows redirect helpers above, operating on the
// signal ucontext (gregs[REG_RIP]/[REG_RSP]) instead of EXCEPTION_POINTERS. The
// faulting RSP is passed in explicitly by the caller because the handler runs on
// the sigaltstack, so a local's address is NOT on the fiber.
#if defined(__linux__) && defined(REG_RIP)

static size_t getPageSizePosix() {
    long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? static_cast<size_t>(p) : 4096;
}

// rsp is the faulting stack pointer (from the ucontext). The guard page is
// included in the lower bound (base, not base+pageSize) so a stack OVERFLOW --
// which faults with rsp descended into the guard -- is still recognized as
// belonging to this fiber. Mirrors the Windows faultingOnActorFiber.
static bool faultingOnActorFiberPosix(uintptr_t rsp) {
    if (!currentActorOwnsFiberStack()) return false;
    uintptr_t base = reinterpret_cast<uintptr_t>(g_currentActorState->stackBase);
    uintptr_t fiberEnd = base + getPageSizePosix() + g_currentActorState->stackSize;
    return rsp >= base && rsp < fiberEnd;
}

static bool faultingOnCoroutineFiberPosix(uintptr_t rsp) {
    if (!currentCoroOwnsFiberStack()) return false;
    uintptr_t base = reinterpret_cast<uintptr_t>(g_currentCoro->stackBase);
    uintptr_t fiberEnd = base + getPageSizePosix() + g_currentCoro->stackSize;
    return rsp >= base && rsp < fiberEnd;
}

// A fault is a fiber stack overflow when SIGSEGV/SIGBUS faults with an address in
// the fiber's guard page [stackBase, stackBase+pageSize) -- the manually
// mprotect'd PAGE_NOACCESS guard, mirroring the Windows isFiberStackOverflow.
static bool isFiberStackOverflowPosix(int sig, void* faultAddr, void* stackBase) {
    if ((sig == SIGSEGV || sig == SIGBUS) && stackBase && faultAddr) {
        uintptr_t fault = reinterpret_cast<uintptr_t>(faultAddr);
        uintptr_t base = reinterpret_cast<uintptr_t>(stackBase);
        return fault >= base && fault < base + getPageSizePosix();
    }
    return false;
}

// Point the faulting ucontext at a fiber-return trampoline as if it had been
// CALL'd: on stack overflow re-park RSP high off the exhausted guard page (else
// the trampoline re-faults immediately), then 16-byte align with a fake return
// slot (SysV entry expects RSP % 16 == 8 after the implied call) and set RIP.
// Mirrors the Windows parkFiberRip.
// The re-parked trampoline runs over the frames it abandons, whose ASan redzones are still
// marked, so those marks go first (as when the pool takes a stack back, context_switch.cpp).
static void parkFiberRipPosix(ucontext_t* uc, uint8_t* stackBase, uint8_t* stackTop, void* returnFn,
                              bool overflow) {
    greg_t* g = uc->uc_mcontext.gregs;
    if (overflow && stackTop) {
        PHORM_ASAN_UNPOISON(stackBase + getPageSizePosix(),
                            static_cast<size_t>(stackTop - stackBase) - getPageSizePosix());
        uintptr_t sp = reinterpret_cast<uintptr_t>(stackTop);
        sp &= ~static_cast<uintptr_t>(15);
        sp -= 128;
        g[REG_RSP] = static_cast<greg_t>(sp);
    }
    uintptr_t sp = static_cast<uintptr_t>(g[REG_RSP]);
    sp &= ~static_cast<uintptr_t>(15);
    sp -= 8;
    *reinterpret_cast<uint64_t*>(sp) = 0;  // no return — abort if used
    g[REG_RSP] = static_cast<greg_t>(sp);
    g[REG_RIP] = reinterpret_cast<greg_t>(returnFn);
}

// Stamp actor death + rewrite RIP to fiber_fault_return. `fromCtx` is the actor's
// own actorCtx normally, or the coro's coroCtx for the coro-in-actor case (skip
// the actor fiber, switch coro->worker) -- mirrors the Windows call sites.
static void redirectActorFaultPosix(ucontext_t* uc, int sig, void* faultAddr,
                                    ActorState* state, SwitchContext* fromCtx) {
    state->exitReason = isFiberStackOverflowPosix(sig, faultAddr, state->stackBase)
                            ? ExitReason::StackOverflow : ExitReason::Exception;
    state->faultCode = static_cast<uint32_t>(sig);
    state->faultRip = reinterpret_cast<void*>(uc->uc_mcontext.gregs[REG_RIP]);
    state->completed = true;
    if (state->runtimeActor) {
        state->runtimeActor->status.store(ActorStatus::Dead);
    }
    t_faultFromCtx = fromCtx;
    parkFiberRipPosix(uc, state->stackBase, state->stackTop, reinterpret_cast<void*>(&fiber_fault_return),
                      state->exitReason == ExitReason::StackOverflow);
}

// Stamp standalone-coro death + rewrite RIP to coro_fault_return.
static void redirectCoroFaultPosix(ucontext_t* uc, int sig, void* faultAddr,
                                   CoroutineContext* ctx) {
    ctx->status = ExecutableStatus::Dead;
    t_faultFromCtx = &ctx->coroCtx;
    parkFiberRipPosix(uc, ctx->stackBase, ctx->stackTop, reinterpret_cast<void*>(&coro_fault_return),
                      isFiberStackOverflowPosix(sig, faultAddr, ctx->stackBase));
}

// Mechanism B entry: if the fault is on an actor/coro JIT fiber, rewrite the
// ucontext to resume at the fault-return trampoline and return true (the handler
// then just returns, and the kernel resumes the fiber). Mirrors the case ladder
// in the Windows fiberSehHandler. SIGABRT is never a recoverable HW fault.
static bool tryRedirectFiberFault(int sig, siginfo_t* info, ucontext_t* uc) {
    if (!uc || sig == SIGABRT) return false;
    uintptr_t rsp = static_cast<uintptr_t>(uc->uc_mcontext.gregs[REG_RSP]);
    void* faultAddr = info ? info->si_addr : nullptr;

    // Coro fiber inside an actor — redirect coro→worker (skip the actor fiber).
    if (g_currentActorState &&
        g_currentActorState->canary == ActorState::CANARY &&
        g_currentActorState->exitReason == ExitReason::Unknown &&
        faultingOnCoroutineFiberPosix(rsp)) {
        redirectActorFaultPosix(uc, sig, faultAddr, g_currentActorState,
                                &g_currentCoro->coroCtx);
        return true;
    }
    // Actor fiber — redirect actor→worker.
    if (g_currentActorState &&
        g_currentActorState->canary == ActorState::CANARY &&
        g_currentActorState->exitReason == ExitReason::Unknown &&
        faultingOnActorFiberPosix(rsp)) {
        redirectActorFaultPosix(uc, sig, faultAddr, g_currentActorState,
                                &g_currentActorState->actorCtx);
        return true;
    }
    // Standalone coro fiber (no enclosing actor) — redirect coro→resumer.
    if (!g_currentActorState && g_currentCoro &&
        g_currentCoro->status != ExecutableStatus::Dead &&
        faultingOnCoroutineFiberPosix(rsp)) {
        redirectCoroFaultPosix(uc, sig, faultAddr, g_currentCoro);
        return true;
    }
    return false;
}

#endif  // __linux__ && REG_RIP

// The fiber half of the reporter's signal handler (crash_report.cpp asks it first).
static FiberFault fiberFault(int sig, void* info, void* uc) {
#if defined(__linux__) && defined(REG_RIP)
    return tryRedirectFiberFault(sig, static_cast<siginfo_t*>(info), static_cast<ucontext_t*>(uc))
               ? FiberFault::Redirected : FiberFault::NotFiber;
#else
    (void)sig;
    (void)info;
    (void)uc;
    return FiberFault::NotFiber;
#endif
}

#endif  // _WIN32

void install() {
#ifdef _WIN32
    g_avTrace = kAvTrace.asBool();   // read here, never inside the handler
#endif
    setFiberFaultHook(&fiberFault);
#if !defined(_WIN32) && defined(__linux__) && defined(REG_RIP)
    phorm_register_throw_cleanup(&cleanupFiberFrameBeforeThrow);
#endif
    installCrashReporter();
}

}  // namespace fiber_seh

#if !defined(_WIN32) && defined(__linux__) && defined(REG_RIP)
// ============================================================================
// C++ throw on a Phorm fiber (Linux) -- the half of Mechanism B a signal
// handler cannot reach
// ============================================================================
// The Windows VEH treats a C++ throw (0xE06D7363) on a fiber we own as a fault
// like any other and redirects to fiber_fault_return, which runs the Phorm
// frame_dtor while the fiber's frames are still INTACT. A C++ throw is not a
// signal, so the POSIX handler above cannot observe one at all -- its set is
// hardware faults only.
//
// Left alone, the throw unwinds natively (JIT frames carry .eh_frame) to
// phorm_actor_entry's catch, which leaves cleanup to the worker's death-cleanup.
// By the time that runs, the unwinder and the catch handler have reused the
// abandoned frame: the coroutine-handle slot at frameRbp-8 can hold the
// ActorState pointer, so the handle fails validation and the drop silently frees
// nothing, stranding a 64KB coroutine fiber stack.
//
// Interposing __cxa_throw puts the cleanup at the one point where the frame is
// guaranteed live: the throw site is DEEPER than every Phorm frame it is about
// to unwind, so running the frame_dtor cannot clobber what it reads. Unlike
// Mechanism B this does NOT abandon the C++ stack -- the throw is chained on
// untouched and still reaches its handler, which the fiber-lock-audit tests
// require (abandoning an in-flight C++ throw leaves CRT/ASan state inconsistent).
//
// The frame_dtor clears currentSuspendId, so the worker's later death-cleanup
// finds -1 and skips.
//
// Two entry points reach this, by how the C++ runtime is linked: the compiler's
// executables interpose __cxa_throw over a shared libstdc++
// (jit_host/cxa_throw_interpose.cpp), and an AOT image, whose libstdc++ is
// static, wraps it with the linker's --wrap (cxa_throw_wrap.cpp).
void fiber_seh::cleanupFiberFrameBeforeThrow() {
    // The REAL stack pointer, not the address of a local.
    //
    // A local's address looks equivalent and is not: under ASan's
    // detect_stack_use_after_return (on by default) locals live on a HEAP "fake
    // stack", so &thrownException is nowhere near the fiber's range and the
    // guard below silently fails, the frame_dtor does not run at the throw site,
    // and the 64KB coroutine stack leaks.
    //
    // Same trap as phorm_stack_headroom(), which does not derive a stack
    // position from a local for the same reason. RSP is unaffected: ASan moves
    // the storage for locals, not the machine stack pointer.
    uintptr_t sp;
    __asm__ volatile("movq %%rsp, %0" : "=r"(sp));

    // Coroutine first, matching the VEH's ordering: a coro fiber running inside
    // an actor is the coro's frame to clean, not the enclosing actor's.
    if (fiber_seh::faultingOnCoroutineFiberPosix(sp) &&
        g_currentCoro->status != ExecutableStatus::Dead) {
        phorm_coro_invoke_frame_dtor(g_currentCoro);
    } else if (fiber_seh::faultingOnActorFiberPosix(sp) &&
               g_currentActorState->exitReason == ExitReason::Unknown) {
        phorm_actor_invoke_frame_dtor(g_currentActorState);
    }
}
#endif

#include <platphorm/fault_guard.h>

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

// The recovery point of the guarded unwind in progress on this thread (null when none), and
// whether the handler resumed the thread there.
static thread_local CONTEXT* t_recovery = nullptr;
static thread_local volatile bool t_faulted = false;

// The faults a read through bad unwind data raises.
static bool isBadRead(DWORD code) {
    return code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR ||
           code == EXCEPTION_DATATYPE_MISALIGNMENT;
}

bool resumeCaughtFault(EXCEPTION_POINTERS* info) {
    CONTEXT* recovery = t_recovery;
    if (!recovery || !isBadRead(info->ExceptionRecord->ExceptionCode)) return false;
    t_recovery = nullptr;
    t_faulted = true;
    *info->ContextRecord = *recovery;
    return true;
}

static LONG WINAPI faultGuardHandler(EXCEPTION_POINTERS* info) {
    return resumeCaughtFault(info) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

// noinline because the recovery point is this frame. The handler resumes the thread with the
// registers RtlCaptureContext saved, as if that call returned a second time; t_faulted, read
// from memory, tells the two returns apart, and nothing the second one reads changes between
// them. A fault can leave `context` part-unwound: every caller ends its walk there.
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
bool unwindFrameCatchingFault(CONTEXT* context, const void* runtimeFunction,
                              unsigned long long imageBase) {
    // Registered at the first walk, so first in the handler list; crash_report's handler asks
    // resumeCaughtFault too, for when it is registered after this one.
    static const PVOID handler = AddVectoredExceptionHandler(1, faultGuardHandler);
    (void)handler;
    CONTEXT* const outer = t_recovery;   // a walk inside a walk (a crash report during a capture)
    CONTEXT recovery;                    // CONTEXT is declared 16-byte aligned, as the capture needs
    t_faulted = false;
    RtlCaptureContext(&recovery);
    if (t_faulted) {
        t_faulted = false;
        t_recovery = outer;
        return false;
    }
    t_recovery = &recovery;
    if (runtimeFunction) {
        PVOID handlerData = nullptr;
        DWORD64 establisher = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, imageBase, context->Rip,
                         static_cast<PRUNTIME_FUNCTION>(const_cast<void*>(runtimeFunction)),
                         context, &handlerData, &establisher, nullptr);
    } else {
        context->Rip = *reinterpret_cast<DWORD64*>(context->Rsp);
        context->Rsp += 8;
    }
    t_recovery = outer;
    return true;
}

#endif

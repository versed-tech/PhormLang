#pragma once
// Fiber lock audit -- durable enforcement against locks stranded on a fiber.
//
// Records C++ locks acquired on fiber-reachable paths and reports any still
// held at fiber_fault_return — the exact point fiber_seh Mechanism B abandons
// the C++ stack (VEH rewrites Rip → fiber_fault_return; C++ EH never runs, so a
// held std::unique_lock/lock_guard destructor never unlocks). A non-empty
// held-set there is a stranded-lock bug (the trackFree -> dump_allocs deadlock
// class). The one checkpoint at fiber_fault_return
// catches ANY stranded lock regardless of which lock or throw site, which is
// why it beats scattering asserts at every throw.
//
// The functions are ALWAYS compiled (so tests + any caller link the real thing
// in every config). The *instrumentation* — the acquire/release/checkpoint call
// sites — is gated behind PHORM_FIBER_LOCK_AUDIT, so the shipped Release build
// has zero audit calls (the thread_local held-set stays empty and unread). The
// ASan gate config defines PHORM_FIBER_LOCK_AUDIT to turn the instrumentation on
// permanently, so the next fiber-path lock-across-fault fails CI. The
// instrumented lock set is minimal (the known fiber-reachable locks:
// AllocInfo::mtx, s_coroMutex); the checkpoint is the safety net for anything
// missed.

// --- always-available mechanism (real in every config) ---
void phorm_fiber_lock_acquired(const void* m);
void phorm_fiber_lock_released(const void* m);
// Report + count every lock still held, then clear (the fiber is being
// abandoned; stale entries must not leak into the next fiber that reuses this
// worker thread). Returns the number seen now.
long phorm_fiber_lock_checkpoint(const char* where);
long phorm_fiber_lock_audit_violations();   // cumulative, test/gate signal
void phorm_fiber_lock_audit_reset();        // test setup

// --- instrumentation macros (compile to nothing unless the audit is on) ---
#ifdef PHORM_FIBER_LOCK_AUDIT

// RAII bracket for a lock_guard scope: declare immediately after the lock_guard.
// Constructed after the lock (recorded held), destroyed before it on the normal
// path — and NOT destroyed at all if the fiber is abandoned mid-scope, which is
// exactly what leaves the entry for the checkpoint to catch.
struct FiberLockAudit {
    const void* m_;
    explicit FiberLockAudit(const void* m) : m_(m) { phorm_fiber_lock_acquired(m); }
    ~FiberLockAudit() { phorm_fiber_lock_released(m_); }
    FiberLockAudit(const FiberLockAudit&) = delete;
    FiberLockAudit& operator=(const FiberLockAudit&) = delete;
};
#define PHORM_FIBER_AUDIT_LOCK(mtx)      FiberLockAudit _phorm_fla(&(mtx))
// Explicit acquire/release for a unique_lock with manual unlock() (where the
// RAII bracket can't mirror the unlock — e.g. unlock-before-throw paths).
#define PHORM_FIBER_AUDIT_ACQUIRE(mtx)   phorm_fiber_lock_acquired(&(mtx))
#define PHORM_FIBER_AUDIT_RELEASE(mtx)   phorm_fiber_lock_released(&(mtx))
#define PHORM_FIBER_AUDIT_CHECKPOINT(w)  phorm_fiber_lock_checkpoint(w)

#else

#define PHORM_FIBER_AUDIT_LOCK(mtx)      ((void)0)
#define PHORM_FIBER_AUDIT_ACQUIRE(mtx)   ((void)0)
#define PHORM_FIBER_AUDIT_RELEASE(mtx)   ((void)0)
#define PHORM_FIBER_AUDIT_CHECKPOINT(w)  ((void)0)

#endif

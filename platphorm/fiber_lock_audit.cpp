#include <platphorm/fiber_lock_audit.h>

#include <vector>
#include <atomic>
#include <cstdio>

// Real mechanism, compiled in every config (instrumentation call sites are what
// the PHORM_FIBER_LOCK_AUDIT macros gate — see the header). With the audit off
// there are no callers of acquire/release/checkpoint, so this state stays empty
// and unread: zero shipped-build cost.

// Locks currently held on THIS thread's fiber-reachable path. thread_local:
// fibers run cooperatively on the worker thread, so the fiber and worker share
// this — but the instrumented locks are only ever held synchronously (never
// across a switch-into-fiber), so a non-empty set at fiber_fault_return means
// the running fiber acquired a lock and was abandoned before releasing it.
static thread_local std::vector<const void*> t_heldFiberLocks;

// Cumulative across the process (all threads/checkpoints). The gate reads this
// after an actors + TRACK_ALLOCS run and fails if non-zero.
static std::atomic<long> g_fiberLockAuditViolations{0};

void phorm_fiber_lock_acquired(const void* m) {
    t_heldFiberLocks.push_back(m);
}

void phorm_fiber_lock_released(const void* m) {
    // Remove the most-recent matching entry (locks nest LIFO; tolerate any
    // order rather than assume it).
    for (size_t i = t_heldFiberLocks.size(); i-- > 0; ) {
        if (t_heldFiberLocks[i] == m) {
            t_heldFiberLocks.erase(t_heldFiberLocks.begin() + i);
            return;
        }
    }
}

long phorm_fiber_lock_checkpoint(const char* where) {
    long n = static_cast<long>(t_heldFiberLocks.size());
    if (n > 0) {
        g_fiberLockAuditViolations.fetch_add(n, std::memory_order_relaxed);
        for (const void* m : t_heldFiberLocks) {
            std::fprintf(stderr,
                "[FIBER_LOCK_AUDIT] STRANDED C++ lock %p held at %s — Mechanism B "
                "abandons the C++ stack here, so this lock will never unlock "
                "(stranded-lock / dump_allocs-deadlock class)\n",
                m, where);
        }
        std::fflush(stderr);
        // The fiber is being abandoned — drop the stale entries so they don't
        // leak into the next fiber that reuses this worker thread.
        t_heldFiberLocks.clear();
    }
    return n;
}

long phorm_fiber_lock_audit_violations() {
    return g_fiberLockAuditViolations.load(std::memory_order_relaxed);
}

void phorm_fiber_lock_audit_reset() {
    t_heldFiberLocks.clear();
    g_fiberLockAuditViolations.store(0, std::memory_order_relaxed);
}

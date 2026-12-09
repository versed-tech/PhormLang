#pragma once

// Race-window perturbation. Compile with -DPHORM_RACE_PERTURB to insert short
// sleeps at suspect concurrency windows so flaky races reproduce
// deterministically in tests. Production builds get a no-op.
//
// Single definition shared by every runtime TU that instruments a window
// (actor_runtime.cpp, thread_runtime.cpp, runtime_io.cpp's io_select park path):
// the banner in particular must fire once for the process, not once per TU that
// happens to include it.
//
// NOTE for measurement: a perturb build injects 200us sleeps into hot paths, so
// nothing timed under it is a valid benchmark. The banner exists so a perturbed
// binary cannot be mistaken for a clean one.

#ifdef PHORM_RACE_PERTURB

#include <cstdint>
#include <cstdio>

// The runtime's microsecond sleep (runtime_helpers.cpp): a high-resolution timer on Windows,
// where std::this_thread::sleep_for rounds 200 us up to the ~15.6 ms timer tick.
extern "C" void phorm_sleep_us(int64_t us);

// One-time banner so benchmark runs can't mistake a perturb-enabled build for a
// clean one. Fires before main() and prints to stderr, so it shows up
// regardless of how the host captures output. Function-local static keeps it to
// exactly one instance across all including TUs.
inline void racePerturbBanner() {
    static const bool once = []() {
        std::fprintf(stderr,
            "[actor-runtime] *** PHORM_RACE_PERTURB ACTIVE: 200us yields in hot critical sections ***\n");
        std::fflush(stderr);
        return true;
    }();
    (void)once;
}

inline void racePerturbYield() {
    racePerturbBanner();
    phorm_sleep_us(200);
}

#else

inline void racePerturbYield() {}

#endif

#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// Register a closure to be called when a signal is received.
// signum is the Signal enum tag (matches POSIX signal numbers).
// closurePtr points to closure struct { func_ptr, env_ptr, env_size }.
// The closure runs on a handler thread (not the signal handler context).
void phorm_on_signal(int64_t signum, int64_t closurePtr);

// Process-wide signal dispositions the runtime needs, once per process (idempotent).
// POSIX: SIGPIPE is ignored while its disposition is still the default, so a write to
// a closed socket or pipe fails with EPIPE instead of killing the process; a host that
// already chose a disposition, or a program that registers a handler, keeps it.
// Windows has no SIGPIPE: a no-op.
void phorm_signal_process_init(void);

#ifdef __cplusplus
}
#endif

#pragma once

#include <atomic>
#include <cstdint>

// A counting semaphore idle actor workers sleep on (the actor-pollers mode: the workers not
// polling I/O). post() adds one permit and wakes one sleeper; waitFor() takes a permit, sleeping
// up to `ms` for one (-1: no limit). Linux: a futex on the permit count, no spin and no yield
// before the sleep (std::counting_semaphore in libstdc++ yields first). Windows: a kernel
// semaphore.
class IdleSemaphore {
public:
    IdleSemaphore();
    ~IdleSemaphore();
    IdleSemaphore(const IdleSemaphore&) = delete;
    IdleSemaphore& operator=(const IdleSemaphore&) = delete;

    void post();
    // Whether a permit was taken (false: `ms` passed first).
    bool waitFor(int ms);

private:
#ifdef _WIN32
    void* handle_;
#else
    std::atomic<uint32_t> permits_{0};
#endif
};

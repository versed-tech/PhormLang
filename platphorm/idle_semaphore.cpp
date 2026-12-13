#include <platphorm/idle_semaphore.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <ctime>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <stdexcept>

#ifdef _WIN32

IdleSemaphore::IdleSemaphore() : handle_(CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr)) {
    if (!handle_) throw std::runtime_error("IdleSemaphore: CreateSemaphoreW failed");
}

IdleSemaphore::~IdleSemaphore() { CloseHandle(handle_); }

void IdleSemaphore::post() { ReleaseSemaphore(handle_, 1, nullptr); }

bool IdleSemaphore::waitFor(int ms) {
    return WaitForSingleObject(handle_, ms < 0 ? INFINITE : static_cast<DWORD>(ms)) == WAIT_OBJECT_0;
}

#else

IdleSemaphore::IdleSemaphore() = default;

IdleSemaphore::~IdleSemaphore() = default;

void IdleSemaphore::post() {
    permits_.fetch_add(1, std::memory_order_release);
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&permits_), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

static int64_t monotonicNs() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

bool IdleSemaphore::waitFor(int ms) {
    const int64_t deadline = ms < 0 ? 0 : monotonicNs() + int64_t(ms) * 1000000;
    for (;;) {
        uint32_t n = permits_.load(std::memory_order_acquire);
        while (n > 0) {
            if (permits_.compare_exchange_weak(n, n - 1, std::memory_order_acquire)) return true;
        }
        timespec rel;
        timespec* relp = nullptr;
        if (ms >= 0) {
            const int64_t left = deadline - monotonicNs();
            if (left <= 0) return false;
            rel.tv_sec = static_cast<time_t>(left / 1000000000);
            rel.tv_nsec = static_cast<long>(left % 1000000000);
            relp = &rel;
        }
        // Sleeps only while the count is still 0; a post between the load and here returns at once.
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&permits_), FUTEX_WAIT_PRIVATE, 0, relp, nullptr, 0);
    }
}

#endif

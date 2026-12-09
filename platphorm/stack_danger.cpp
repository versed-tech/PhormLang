#include <platphorm/stack_danger.h>

#include <atomic>

// The x86-64-v4 thunk saves 32 zmm (2048 bytes) where the v3 one saves 16 ymm (512), so a v4
// margin is 2048 bytes larger.
static std::atomic<uintptr_t> g_stackDangerBytes{2048};

uintptr_t phormStackDangerBytes() {
    return g_stackDangerBytes.load(std::memory_order_relaxed);
}

void phormRaiseStackDangerLevel(int level) {
    const uintptr_t want = level >= 4 ? 4096 : 2048;
    uintptr_t have = g_stackDangerBytes.load(std::memory_order_relaxed);
    while (have < want && !g_stackDangerBytes.compare_exchange_weak(have, want, std::memory_order_relaxed)) {}
}

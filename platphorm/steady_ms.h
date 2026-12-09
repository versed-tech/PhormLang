#pragma once

#include <chrono>
#include <cstdint>

// Steady-clock wall time in milliseconds: the one clock actor receive deadlines, I/O
// deadlines, the worker's poll-timeout clamp and the allocator's decay are measured on.
inline int64_t steadyNowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

#pragma once

#include <cmath>
#include <cstdint>

// ROUNDSD / ROUNDSS / VROUND*'s imm8 applied to one lane: bits 0-1 the mode (0 nearest-even,
// 1 floor, 2 ceil, 3 truncate), bit 2 "the MXCSR's mode instead", which Phorm keeps at
// nearest-even, bit 3 only suppresses the inexact exception. The interpreter and the
// constant folder both round through this, so they cannot disagree.
template <typename T>
inline T sseRound(T x, int64_t imm) {
    if (imm & 4) return std::nearbyint(x);
    switch (imm & 3) {
        case 0: return std::nearbyint(x);
        case 1: return std::floor(x);
        case 2: return std::ceil(x);
        default: return std::trunc(x);
    }
}

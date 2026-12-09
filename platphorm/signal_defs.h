#pragma once

// ============================================================================
// Signal Enum Definition (POSIX signals 0-15)
// ============================================================================
//
// Shared between compiler (type registration) and runtime (signal handling).
// Tag values match POSIX signal numbers directly.

#define SIGNAL_VARIANTS(X) \
    X(_0,    0)  \
    X(HUP,   1)  \
    X(INT,   2)  \
    X(QUIT,  3)  \
    X(ILL,   4)  \
    X(TRAP,  5)  \
    X(ABRT,  6)  \
    X(BUS,   7)  \
    X(FPE,   8)  \
    X(KILL,  9)  \
    X(USR1, 10)  \
    X(SEGV, 11)  \
    X(USR2, 12)  \
    X(PIPE, 13)  \
    X(ALRM, 14)  \
    X(TERM, 15)

namespace SignalTag {
    #define X(name, tag) constexpr uint8_t name = tag;
    SIGNAL_VARIANTS(X)
    #undef X
}

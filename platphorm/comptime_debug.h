#pragma once

#include <platphorm/runtime_flags.h>   // kComptimeDebug

#include <cstdio>

// COMPTIME_DEBUG -> PHORM_COMPTIME_DEBUG (--flag comptime-debug). Verbose tracing
// for the comptime-execution machinery (#run freeze/thaw, #literal/#insert).
// Distinct from cfg-debug (CFG pipeline), dump-ir (IR text), dump-trace (whole-
// program instruction trace). The gate reads the flag directly.
//
// Usage:
//   COMPTIME_LOG("freeze-store MOV_MR rd=%d addr=0x%llx\n", rd, addr);

#define COMPTIME_LOG(fmt, ...) \
    do { \
        if (kComptimeDebug) { \
            std::fprintf(stderr, "[comptime] " fmt, ##__VA_ARGS__); \
            std::fflush(stderr); \
        } \
    } while (0)

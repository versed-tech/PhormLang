#pragma once

// ============================================================================
// JIT Debug Output
// ============================================================================
//
// Runtime-configurable debug output for JIT compilation.
// Enable by setting environment variable PHORM_JIT_DEBUG=1
//
// Usage:
//   JIT_DEBUG_PRINT("Compiling function: %s\n", funcName);
//   JIT_DEBUG_FUNC(funcName);

#include <platphorm/runtime_flags.h>   // kJit / kJitDebug

#include <cstdio>

// The flags ARE the state -- no local caching. jit_debug_set /
// jit_disabled_force_set override via Flag::setFromString: the byte-dump tools
// (compileDumpImpl) force a JIT-on environment without the caller setting
// PHORM_JIT. The JIT is the default: disabled only by jit=0.
inline bool jit_debug_enabled() {
    static const bool on = kJitDebug.asBool();
    return on;
}
inline void jit_debug_set(bool on) { kJitDebug.setFromString(on ? "1" : "0"); }

inline bool jit_disabled() { return !kJit; }
inline void jit_disabled_force_set(bool disabled) { kJit.setFromString(disabled ? "0" : "1"); }

#define JIT_DEBUG_PRINT(fmt, ...) \
    do { \
        if (jit_debug_enabled()) { \
            fprintf(stderr, "[JIT] " fmt, ##__VA_ARGS__); \
            fflush(stderr); \
        } \
    } while(0)

#define JIT_DEBUG_FUNC(funcName) \
    do { \
        if (jit_debug_enabled()) { \
            fprintf(stderr, "[JIT] ======== Function: %s ========\n", funcName); \
            fflush(stderr); \
        } \
    } while(0)

#define JIT_DEBUG_SOURCE(source) \
    do { \
        if (jit_debug_enabled()) { \
            fprintf(stderr, "[JIT] --- FASM source ---\n%s\n[JIT] --- end source ---\n", source); \
            fflush(stderr); \
        } \
    } while(0)

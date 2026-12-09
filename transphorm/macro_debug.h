#pragma once

#include <transphorm/phorm_flags.h>   // kMacroDebug

#include <cstdio>
#include <cstdarg>
#include <thread>
#include <functional>

// PHORM_MACRO_DEBUG (--flag macro-debug). Top-to-bottom trace of the macro /
// comptime machinery: quote/graft/sigil instantiation, the comptime-eval IR
// pipeline + per-function materialize, buildReturnPoints, the interpreter's
// CALL/RET returnPoint handling, and the per-function serve. Every line carries
// a thread id so the parallel-compile interleaving is visible.

inline unsigned macroDbgTid() {
    return static_cast<unsigned>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

// Single-write log: format the whole line (prefix + message + newline) into one
// buffer and emit with ONE fwrite, so concurrent threads never interleave a line.
inline void macroLogLine(const char* fmt, ...) {
    char buf[1024];
    int n = std::snprintf(buf, sizeof(buf), "[macro tid=%08x] ", macroDbgTid());
    if (n < 0 || n >= (int)sizeof(buf)) n = 0;
    va_list ap; va_start(ap, fmt);
    int m = std::vsnprintf(buf + n, sizeof(buf) - n - 1, fmt, ap);
    va_end(ap);
    int total = (m < 0) ? n : n + m;
    if (total > (int)sizeof(buf) - 2) total = (int)sizeof(buf) - 2;
    buf[total] = '\n'; buf[total + 1] = '\0';
    std::fwrite(buf, 1, (size_t)total + 1, stderr);
}

#define MACRO_LOG(...) \
    do { if (kMacroDebug) { macroLogLine(__VA_ARGS__); } } while (0)

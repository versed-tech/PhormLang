#pragma once

#include <transphorm/phorm_flags.h>   // kInlineDebug

#include <cstdio>

// PHORM_INLINE_DEBUG (--flag inline-debug). The inliner's decision trace, across both
// halves of the decision: ELIGIBILITY in the type checker (`shouldAutoInline`, `[spec]`)
// and the per-callsite PRICE in IRGen (`[inline-price]`, `[inline-param]`). Reading one
// without the other explains nothing -- a body that never becomes eligible is never
// priced, and a priced decline says nothing about why a body was eligible -- so both
// print under the one flag and share this predicate and macro, so every line of both
// halves carries the `[inline]` prefix and grepping one tag shows the whole decision.

inline bool inlineDebugEnabled() {
    // Read ONCE into a static: the flag is settled after the command line and
    // environment are parsed, and this is called per callsite.
    static const bool on = kInlineDebug.asBool();
    return on;
}

#define INLINE_DEBUG_PRINT(fmt, ...) \
    do { \
        if (inlineDebugEnabled()) { \
            std::fprintf(stderr, "[inline] " fmt, ##__VA_ARGS__); \
            std::fflush(stderr); \
        } \
    } while (0)

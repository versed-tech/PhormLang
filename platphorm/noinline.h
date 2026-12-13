// noinline.h -- PHORM_NOINLINE, a function the compiler must call and never inline.
//
// For accessors whose CALL is the point: a thread_local read inside a function of its own
// computes the thread's TLS block on the thread executing the call. Inlined, the read can reuse
// a block the caller computed earlier, and a fiber switch in between may have moved the caller to
// another thread (MSVC keeps the block in a callee-saved register; GCC and Clang keep the thread
// pointer the same way).
#pragma once

#if defined(_MSC_VER)
#define PHORM_NOINLINE __declspec(noinline)
#else
#define PHORM_NOINLINE __attribute__((noinline))
#endif

// PHORM_ALWAYS_INLINE, the opposite: a helper that must become part of its caller's frame. Used
// where the frame count itself costs: each frame a fiber returns through after a switch is a
// return the CPU mispredicts, its return-address predictions having been made on the other stack.
// A caller that absorbs a switch this way must itself read no thread_local (the rule above).
#if defined(_MSC_VER)
#define PHORM_ALWAYS_INLINE __forceinline
#else
#define PHORM_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

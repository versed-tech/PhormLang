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

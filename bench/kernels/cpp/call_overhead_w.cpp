// call_overhead_w kernel -- C/C++ equivalent of bench/kernels/call_overhead_w.phorm.
//
// The control for call_overhead: the same loop, call count and carried
// recurrence, with the callee's parameter and return widened to 64 bits. The
// difference between the two rows prices the narrow-int canonicalization a
// Phorm callee emits at both ends (`movx rcx, ecx` / `movx rax, eax`), which
// gcc does not emit for the same source.
//
// Header-free: Phorm i64 maps to the built-in long long on x86-64.

// MSVC and GCC/clang spell the attribute differently, and clang defines
// _MSC_VER under clang-cl -- test __clang__ first or the MSVC branch captures
// it. Same form call_overhead.cpp uses.
#if defined(_MSC_VER) && !defined(__clang__)
#  define NOINLINE __declspec(noinline)
#else
#  define NOINLINE __attribute__((noinline))
#endif

NOINLINE long long tick_w(long long x) { return x + 1; }

long long call_overhead_w(int iters) {
    long long t = 0;
    for (int i = 0; i < iters; ++i) {
        t = tick_w(t);
    }
    return t;
}

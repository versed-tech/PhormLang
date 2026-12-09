// call_overhead kernel -- C/C++ equivalent of bench/kernels/call_overhead.phorm.
//
// Measures a CALL that survives inlining, and nothing else: call, return,
// argument setup, prologue/epilogue. The callee is one add, almost nothing is
// live across it, and `t` is carried through the return value so consecutive
// calls cannot overlap in the out-of-order engine.
//
// inline_leaves.{phorm,cpp} is the kernel whose leaves all inline away, so it
// does not measure this. Header-free: Phorm i64 maps to the built-in long long on x86-64.

// MSVC and GCC/clang spell the attribute differently, and clang defines
// _MSC_VER under clang-cl -- test __clang__ first or the MSVC branch captures
// it. Same form callpress.cpp uses.
#if defined(_MSC_VER) && !defined(__clang__)
#  define NOINLINE __declspec(noinline)
#else
#  define NOINLINE __attribute__((noinline))
#endif

NOINLINE int tick(int x) { return x + 1; }

long long call_overhead(int iters) {
    int t = 0;
    for (int i = 0; i < iters; ++i) {
        t = tick(t);
    }
    return (long long)t;
}

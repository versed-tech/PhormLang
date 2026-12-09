// callpress_norec kernel -- C/C++ equivalent of bench/kernels/callpress_norec.phorm.
// Header-free. Keep the two sides in step: same accumulators, same guards, same
// mix constants, or the checksums diverge and the comparison is meaningless.
//
// The CONTROL for callpress.cpp: byte-for-byte the same kernel except that the
// call takes the loop counters instead of accumulators (`cp_step_nr(j, i)` vs
// `cp_step(a0 + j, a1 ^ i)`), which removes the loop-carried dependency THROUGH
// the call while leaving the across-call live set unchanged. Read
// bench/kernels/callpress_norec.phorm's header for what the pair isolates and
// how to read the result.
//
// A non-inlined call in a hot loop with eight values live across it, plus two
// guarded blocks at deliberately different frequencies (~7/8 and ~1/1024). See
// the .phorm for why each of those properties is required.

// NOINLINE must hold on all three bench compilers, and they do not agree on the
// spelling. clang defines _MSC_VER under clang-cl, so test __clang__ first or
// the MSVC branch captures it.
#if defined(_MSC_VER) && !defined(__clang__)
#  define NOINLINE __declspec(noinline)
#else
#  define NOINLINE __attribute__((noinline))
#endif

NOINLINE int cp_step_nr(int x, int y) {
    int a = x * 1664525 + 1013904223;
    int b = y * 22695477 + 1;
    return (a ^ (b >> 7)) + (a >> 11);
}

long long cp_run_nr(int iters, int n) {
    int a0 = 1,  a1 = 2,  a2 = 3,  a3 = 5;
    int a4 = 7,  a5 = 11, a6 = 13, a7 = 17;
    int a8 = 19, a9 = 23, a10 = 29, a11 = 31;
    int a12 = 37, a13 = 41, a14 = 43, a15 = 47;
    int a16 = 53, a17 = 59, a18 = 61, a19 = 67;
    // Transit w.r.t. the inner loop (written before it, read after it, never
    // inside) and cold-use-only (read only in the rare guard). See the .phorm.
    int c0 = iters * 7 + 1;
    int c1 = n * 13 + 3;
    int c2 = (iters ^ n) + 5;
    int c3 = (iters + n) * 3;
    int d0 = 211, d1 = 223;
    // Read only in the OUTER loop's frequently-taken guard, live across the
    // inner loop (and so across the call). See the .phorm.
    int e0 = (iters | 5) + 9;
    int e1 = (n * 3) ^ 17;
    for (int i = 0; i < iters; ++i) {
        for (int j = 0; j < n; ++j) {
            // The one difference from callpress.cpp: arguments are the loop
            // counters, so no call's argument depends on a prior call's result.
            int t = cp_step_nr(j, i);
            a0 = a0 + t;
            a1 = a1 ^ (t + 1);
            a2 = a2 + (t & 255);
            a3 = a3 ^ (t >> 3);
            a8 = a8 + (t | 1);
            a9 = a9 ^ (t + a8);
            a10 = a10 + (t & 63);
            a11 = a11 ^ (t >> 5);
            a12 = a12 + (t & 31);
            a13 = a13 ^ (t + 3);
            a14 = a14 + (t & 7);
            a15 = a15 ^ (t + 5);
            a16 = a16 + (t | 3);
            a17 = a17 ^ (t >> 9);
            a18 = a18 + (t & 127);
            a19 = a19 ^ (t + 11);
            if ((t & 7) != 0) {
                a4 = a4 + a5 + t;
            }
            if ((t & 1023) == 0) {
                a6 = a6 ^ (a7 + t);
                a7 = a7 + 1;
                a2 = a2 + d0 + d1;
            }
            a5 = a5 + (t & 15);
        }
        if ((a0 & 3) != 0) {
            a9 = a9 + e0 + e1;
        }
    }
    return (long long)a0 + (long long)a1 + (long long)a2 + (long long)a3
         + (long long)a4 + (long long)a5 + (long long)a6 + (long long)a7
         + (long long)a8 + (long long)a9 + (long long)a10 + (long long)a11
         + (long long)a12 + (long long)a13 + (long long)a14 + (long long)a15
         + (long long)a16 + (long long)a17 + (long long)a18 + (long long)a19
         + (long long)c0 + (long long)c1 + (long long)c2 + (long long)c3
         + (long long)d0 + (long long)d1 + (long long)e0 + (long long)e1;
}

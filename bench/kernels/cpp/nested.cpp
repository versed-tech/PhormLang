// Nested const-trip loop kernels — C/C++ equivalent of bench/kernels/nested.phorm.
// Line-for-line: an 8x8 nest run `iters` times. clang/msvc fully flatten the
// nest (and fold the compile-time-known form); Phorm's full-unroll does only the
// inner loop. NOVEC keeps the comparison scalar (the scalar bench build turns
// Phorm's loop and SLP vectorizers off as well): under -DPHORM_NOVEC (the bench scalar build, msvc) it expands to the
// no-vectorize pragma; for clang the -fno-vectorize flag handles it.
//
// READING THE NUMBERS: nested_ct (and partly nested_rt) are NOT codegen
// comparisons. clang's scalar evolution recognises the nest computes a
// closed-form polynomial in the trip count and replaces the WHOLE loop with
// arithmetic -- nested_ct lowers to `(iters-1)*2017 + (iters-1)*(iters-2)/2 +
// 2016`, no loop at all (it takes `iters` as a runtime arg, so this is loop
// reduction, not constant-folding). So its ~0us vs Phorm's full run measures an
// ANALYSIS Phorm lacks (closed-form loop reduction), not instruction-selection
// quality. nested_fp is the clean nested-loop codegen test: strict-IEEE FP is
// non-associative, which blocks the reduction, so all three actually run the
// 8x8 nest and the gap is unroll/scheduling quality.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long nested_rt(int iters) {
    long long acc = 0;
    for (int k = 0; k < iters; ++k) {
        int s = 0;
        for (int i = 0; i < 8; ++i)
            NOVEC
            for (int j = 0; j < 8; ++j)
                s += (i * 8 + j) + k;
        acc += s;
    }
    return acc;
}

long long nested_ct(int iters) {
    long long acc = 0;
    for (int k = 0; k < iters; ++k) {
        int s = 0;
        for (int i = 0; i < 8; ++i)
            NOVEC
            for (int j = 0; j < 8; ++j)
                s += i * 8 + j;
        acc += (long long)s + (long long)k;
    }
    return acc;
}

// Pure-unroll variant: strict-IEEE FP reduction over a runtime buffer. Non-
// associative FP under /fp:precise blocks strength-reduction/folding; the
// `+ (double)k` blocks hoisting. All three compilers run the full 8x8 nest
// every iteration -- the gap is unroll/scheduling quality, not analysis.
long long nested_fp(int iters) {
    double buf[64];
    for (int t = 0; t < 64; ++t) buf[t] = (double)t * 1.5 + (double)(iters & 1);
    double acc = 0.0;
    for (int k = 0; k < iters; ++k) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i)
            NOVEC
            for (int j = 0; j < 8; ++j)
                s = s + buf[i * 8 + j] + (double)k;
        acc += s;
    }
    return (long long)acc;
}

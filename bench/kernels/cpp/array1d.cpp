// 1D array kernels -- C/C++ equivalent of bench/kernels/array1d.phorm.
// Line-for-line: one affine induction variable over one or two contiguous
// arrays, in three dependence structures -- a loop-carried store chain
// (prefix_sum), independent iterations with a loop-invariant scalar (saxpy),
// and a serial reduction (dot). NOVEC keeps the comparison scalar (the scalar
// bench build turns Phorm's loop and SLP vectorizers off as well): under -DPHORM_NOVEC (the bench scalar build, msvc) it
// expands to the no-vectorize pragma; for clang the -fno-vectorize flag handles
// it.
//
// READING THE NUMBERS: saxpy and dot are the ones a vectorizer would transform
// out of recognition, which is why the scalar build matters here more than
// anywhere else in the corpus. prefix_sum cannot be vectorized by anyone at
// -O2: dst[i] depends on dst[i-1], so its number is a straight scalar codegen
// comparison in every configuration.
//
// The FP inputs are exactly representable on purpose -- see the header of the
// .phorm twin. clang contracts `a*x + y` to an FMA and other engines may not;
// with exact inputs both give bit-identical results, and the harness compares
// checksums by exact equality.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long prefix_sum(int* dst, int* src, int n, int iters) {
    long long ck = 0;
    for (int t = 0; t < iters; ++t) {
        dst[0] = src[0] + t;
        NOVEC
        for (int i = 1; i < n; ++i)
            dst[i] = dst[i - 1] + src[i];
        ck += dst[n - 1];
    }
    return ck;
}

long long saxpy(double* y, double* x, double a, int n, int iters) {
    double ck = 0.0;
    for (int t = 0; t < iters; ++t) {
        NOVEC
        for (int i = 0; i < n; ++i)
            y[i] = a * x[i] + y[i];
        ck += y[0];
    }
    return (long long)ck;
}

long long dot(double* x, double* y, int n, int iters) {
    double ck = 0.0;
    for (int t = 0; t < iters; ++t) {
        double s = 0.0;
        NOVEC
        for (int i = 0; i < n; ++i)
            s = s + x[i] * y[i];
        ck += s;
    }
    return (long long)ck;
}

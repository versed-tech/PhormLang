// One-dimensional vectorization modes -- C++ twin of bench/kernels/vec_modes.phorm,
// line for line. See that file's header for what each kernel isolates.

// MSVC x64 has no flag to disable auto-vectorization; `#pragma loop(no_vector)`
// disables it for the next loop. NOVEC expands to that pragma ONLY under
// -DPHORM_NOVEC (the bench scalar build); it is empty for clang/gcc and for the
// vectorized build.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long saxpy_f32(float* x, float* b, float* y, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        float a = (float)(t % 4 + 1);
        NOVEC
        for (long long i = 0; i < n; ++i) { y[i] = a * x[i] + b[i]; }
        acc += (long long)y[(long long)t % n];
    }
    return acc;
}

// Phorm `int` arithmetic wraps; unsigned addition is the portable spelling of the
// same bits (the bench also builds with -fwrapv).
long long isum_i32(int* a, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = t;
        NOVEC
        for (long long i = 0; i < n; ++i) { s = (int)((unsigned)s + (unsigned)a[i]); }
        acc += (long long)s;
    }
    return acc;
}

long long isum_i64(long long* a, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        long long s = (long long)t;
        NOVEC
        for (long long i = 0; i < n; ++i) { s = (long long)((unsigned long long)s + (unsigned long long)a[i]); }
        acc += s;
    }
    return acc;
}

long long fmax_f64(double* x, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double m = (double)(-t);
        NOVEC
        for (long long i = 0; i < n; ++i) {
            if (x[i] > m) { m = x[i]; }
        }
        acc += (long long)m + (long long)t;
    }
    return acc;
}

long long cvt_i32_f64(int* a, double* y, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double s = (double)(t % 3 + 1);
        NOVEC
        for (long long i = 0; i < n; ++i) { y[i] = (double)a[i] * s; }
        acc += (long long)y[(long long)t % n];
    }
    return acc;
}

long long select_f64(double* x, double* y, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double th = (double)(t % 5);
        NOVEC
        for (long long i = 0; i < n; ++i) { y[i] = x[i] > th ? x[i] * 2.0 : x[i] + 1.0; }
        acc += (long long)y[(long long)t % n];
    }
    return acc;
}

long long cmul_aos(double* a, double* b, double* o, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double s = (double)(t % 3 + 1);
        NOVEC
        for (long long i = 0; i < n; ++i) {
            long long r = 2 * i;
            double ar = a[r];
            double ai = a[r + 1];
            double br = b[r] * s;
            double bi = b[r + 1] * s;
            o[r] = ar * br - ai * bi;
            o[r + 1] = ar * bi + ai * br;
        }
        acc += (long long)o[2 * ((long long)t % n) + 1];
    }
    return acc;
}

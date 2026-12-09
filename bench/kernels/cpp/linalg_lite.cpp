// Dense linear-algebra shapes for the vectorizer -- C++ twin of
// bench/kernels/linalg_lite.phorm, line for line. See that file's header for what each
// kernel isolates.

// MSVC x64 has no flag to disable auto-vectorization; `#pragma loop(no_vector)`
// disables it for the next loop. NOVEC expands to that pragma ONLY under
// -DPHORM_NOVEC (the bench scalar build); it is empty for clang/gcc and for the
// vectorized build.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long gemv_row(double* A, double* x, double* y, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        for (long long i = 0; i < n; ++i) {
            long long row = i * n;
            double s = (double)(t % 3);
            NOVEC
            for (long long j = 0; j < n; ++j) { s = s + A[row + j] * x[j]; }
            y[i] = s;
        }
        acc += (long long)y[(long long)t % n];
    }
    return acc;
}

long long gemv_col(double* A, double* x, double* y, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        NOVEC
        for (long long i = 0; i < n; ++i) { y[i] = (double)(t % 3); }
        for (long long j = 0; j < n; ++j) {
            long long col = j * n;
            double xj = x[j];
            NOVEC
            for (long long i = 0; i < n; ++i) { y[i] = y[i] + A[col + i] * xj; }
        }
        acc += (long long)y[(long long)t % n];
    }
    return acc;
}

long long ger(double* A, double* x, double* y, double* O, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double alpha = (double)(t % 4 + 1);
        for (long long i = 0; i < n; ++i) {
            long long row = i * n;
            double ax = alpha * x[i];
            NOVEC
            for (long long j = 0; j < n; ++j) { O[row + j] = A[row + j] + ax * y[j]; }
        }
        acc += (long long)O[((long long)t % n) * n + n - 1];
    }
    return acc;
}

long long transpose(double* A, double* B, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double s = (double)(t % 3 + 1);
        for (long long i = 0; i < n; ++i) {
            long long row = i * n;
            NOVEC
            for (long long j = 0; j < n; ++j) { B[j * n + i] = A[row + j] * s; }
        }
        acc += (long long)B[(long long)t % n];
    }
    return acc;
}

long long conv1d(double* x, double* y, long long n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double w0 = (double)(t % 3 + 1);
        double w1 = 2.0;
        double w2 = (double)(t % 2 + 1);
        double w3 = 3.0;
        NOVEC
        for (long long i = 0; i < n - 3; ++i) {
            y[i] = w0 * x[i] + w1 * x[i + 1] + w2 * x[i + 2] + w3 * x[i + 3];
        }
        acc += (long long)y[(long long)t % (n - 3)];
    }
    return acc;
}

long long mm4x4(double* A, double* B, double* C, long long nb, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        double s0 = (double)(t % 2);
        for (long long b = 0; b < nb; ++b) {
            long long o = b * 16;
            for (long long i = 0; i < 4; ++i) {
                for (long long j = 0; j < 4; ++j) {
                    double s = s0;
                    NOVEC
                    for (long long k = 0; k < 4; ++k) { s = s + A[o + i * 4 + k] * B[o + k * 4 + j]; }
                    C[o + i * 4 + j] = s;
                }
            }
        }
        acc += (long long)C[((long long)t % nb) * 16 + 5];
    }
    return acc;
}

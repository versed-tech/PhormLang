// PolyBench-lite ports -- C/C++ equivalent of bench/kernels/polybench_lite.phorm.
// Line-for-line: gesummv (two row-major dot products fused in one loop) and atax
// (a row dot product, then that row scattered into y as a column update).
//
// Strict IEEE, as everywhere in this bench: no fast-math, so no engine may
// reassociate the adds, and the integer-valued inputs keep every result exact.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long gesummv(double* A, double* B, double* x, double* y, double* tmp, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        double alpha = 1.5 + (double)(t % 4);
        double beta = 1.25;
        int i = 0;
        while (i < n) {
            tmp[i] = 0.0;
            y[i] = 0.0;
            int j = 0;
            NOVEC
            while (j < n) {
                tmp[i] = A[i * n + j] * x[j] + tmp[i];
                y[i] = B[i * n + j] * x[j] + y[i];
                ++j;
            }
            y[i] = alpha * tmp[i] + beta * y[i];
            ++i;
        }
        acc += (long long)y[t % n];
        ++t;
    }
    return acc;
}

long long atax(double* A, double* x, double* y, double* tmp, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        double scale = (double)(1 + t % 4);
        int i = 0;
        NOVEC
        while (i < n) {
            y[i] = 0.0;
            ++i;
        }
        i = 0;
        while (i < n) {
            tmp[i] = 0.0;
            int j = 0;
            NOVEC
            while (j < n) {
                tmp[i] = tmp[i] + A[i * n + j] * x[j];
                ++j;
            }
            tmp[i] = tmp[i] * scale;
            j = 0;
            NOVEC
            while (j < n) {
                y[j] = y[j] + A[i * n + j] * tmp[i];
                ++j;
            }
            ++i;
        }
        acc += (long long)y[t % n];
        ++t;
    }
    return acc;
}

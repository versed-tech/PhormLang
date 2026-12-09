// Must-not-break controls -- C/C++ equivalent of bench/kernels/negative_controls.phorm.
// Built without -ffast-math (native_cc's flags), so ordered_fp_sum's adds may not be
// reassociated here either.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long volatile_acc(int* src, int* acc, int n, int iters) {
    long long ck = 0;
    int t = 0;
    while (t < iters) {
        acc[0] = t;
        int i = 0;
        NOVEC
        while (i < n) {
            acc[0] = acc[0] + src[i];
            ++i;
        }
        ck += (long long)acc[0];
        ++t;
    }
    return ck;
}

long long ordered_fp_sum(double* x, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        double s = (double)t;
        int i = 0;
        NOVEC
        while (i < n) {
            s = s + x[i];
            ++i;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

long long opaque_div(int* a, int* d, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int s = t;
        int i = 0;
        NOVEC
        while (i < n) {
            s = s + a[i] / d[i];
            ++i;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

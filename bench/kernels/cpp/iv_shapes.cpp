// Induction-variable shapes -- C/C++ equivalent of bench/kernels/iv_shapes.phorm.
// Line-for-line: the same while loops, the same int arithmetic (wrapping, -fwrapv).
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long geom_series(int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int r = 3 + t % 8;
        int s = 0;
        int i = 0;
        NOVEC
        while (i < n) {
            s = s * r + 1;
            ++i;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

long long countdown_iv(int* a, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int s = t;
        int k = n;
        NOVEC
        while (k > 0) {
            s = s + a[k - 1] * k;
            --k;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

long long strided_sum(int* a, int n, int iters) {
    long long acc = 0;
    int m = n / 3;
    int t = 0;
    while (t < iters) {
        int s = t;
        int i = 0;
        NOVEC
        while (i < m) {
            s = s + a[i * 3];
            ++i;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

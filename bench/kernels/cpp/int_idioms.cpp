// Integer idioms -- C/C++ equivalent of bench/kernels/int_idioms.phorm.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long mul_high_pattern(unsigned int* a, unsigned int* b, int n, int iters) {
    unsigned long long acc = 0;
    int t = 0;
    while (t < iters) {
        unsigned long long s = (unsigned long long)t;
        int i = 0;
        NOVEC
        while (i < n) {
            s = s + (((unsigned long long)a[i] * (unsigned long long)b[i]) >> 32);
            ++i;
        }
        acc = acc + s;
        ++t;
    }
    return (long long)acc;
}

long long sdiv_const(int* a, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int s = t;
        int i = 0;
        NOVEC
        while (i < n) {
            int v = a[i];
            s = s + v / 7 + v / 10 - v % 3;
            ++i;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

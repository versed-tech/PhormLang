// Select-or-branch arithmetic -- C/C++ equivalent of bench/kernels/select_arith.phorm.
// A clamp written as two conditional expressions, a sum of absolute differences written as
// `d < 0 ? -d : d`, and two conditional counts (`if (c) ++k`), one over ints and one over
// bytes.
//
// Neither uses std::min / std::max / abs: the point is the conditional the
// source spells out and whether the compiler turns it into a cmov, which a
// library call would decide for it.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long clamp_loop(int* dst, int* src, int n, int lo, int hi, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int l = lo + t % 8;
        long long sum = 0;
        int i = 0;
        NOVEC
        while (i < n) {
            int v = src[i];
            v = v < l ? l : v;
            v = v > hi ? hi : v;
            dst[i] = v;
            sum += (long long)v;
            ++i;
        }
        acc += sum;
        ++t;
    }
    return acc;
}

long long abs_diff_sum(unsigned char* a, unsigned char* b, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int off = t % 8;
        int sum = 0;
        int i = 0;
        NOVEC
        while (i < n) {
            int d = (int)a[i] - (int)b[i] + off;
            sum += d < 0 ? -d : d;
            ++i;
        }
        acc += (long long)sum;
        ++t;
    }
    return acc;
}

long long count_if(int* src, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int thr = 124 + t % 8, k = 0;
        NOVEC
        for (int i = 0; i < n; ++i)
            if (src[i] > thr) ++k;
        acc += k;
    }
    return acc;
}

long long count_lt_u8(unsigned char* a, int n, int iters) {
    long long total = 0;
    for (int t = 0; t < iters; ++t) {
        const int below = 124 + t % 8;
        int hits = 0;
        NOVEC
        for (int i = 0; i < n; ++i) {
            if ((int)a[i] < below) { ++hits; }
        }
        total += hits;
    }
    return total;
}

// Stream compaction -- C/C++ equivalent of bench/kernels/filter_compact.phorm.
// Line-for-line: keep elements above a moving threshold, written densely through
// a write index that advances only on a kept element.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long filter_compact(int* dst, int* src, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int thr = 112 + (t % 8) * 4;
        int k = 0;
        int i = 0;
        NOVEC
        while (i < n) {
            int v = src[i];
            if (v > thr) {
                dst[k] = v;
                ++k;
            }
            ++i;
        }
        acc += (long long)k;
        if (k > 0) { acc += (long long)dst[k - 1]; }
        ++t;
    }
    return acc;
}

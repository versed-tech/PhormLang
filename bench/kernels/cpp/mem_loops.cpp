// Explicit memory loops -- C/C++ equivalent of bench/kernels/mem_loops.phorm.
// Neither loop is a plain memcpy / memset, so neither compiler can call the library.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long memcpy_loop(int* dst, int* src, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int key = t * 7;
        int i = 0;
        NOVEC
        while (i < n) {
            dst[i] = src[i] ^ key;
            ++i;
        }
        acc += (long long)dst[t % n];
        ++t;
    }
    return acc;
}

long long memset_loop(int* dst, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int v = t * 16843009 + 1;
        int i = 0;
        NOVEC
        while (i < n) {
            dst[i] = v;
            ++i;
        }
        acc += (long long)dst[(t * 7) % n];
        ++t;
    }
    return acc;
}

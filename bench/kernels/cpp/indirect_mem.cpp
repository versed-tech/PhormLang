// Indirect-memory kernels -- C/C++ equivalent of bench/kernels/indirect_mem.phorm.
// Line-for-line: a non-affine load (gather_sum), a non-affine store
// (scatter_add) and the canonical indirect increment (histogram_u8). Every
// other memory kernel in the corpus addresses affinely; these address through a
// value loaded at run time.
//
// READING THE NUMBERS: none of the three can be strength-reduced, and a
// vectorizer needs gather/scatter to touch them at all, so the scalar build is
// close to what every engine emits anyway. That makes this group the cleanest
// instruction-selection comparison in the corpus -- and a negative control for
// any pass claiming an LSR or dependence-analysis win, since there is no affine
// address here to improve.
//
// The index array is a scrambled permutation, not the identity: an identity
// index would let the prefetcher and the dependence test treat all three as
// affine walks and the kernels would measure nothing.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long gather_sum(int* a, int* idx, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = t;
        NOVEC
        for (int i = 0; i < n; ++i)
            s = s + a[idx[i]];
        acc += s;
    }
    return acc;
}

long long scatter_add(int* a, int* idx, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        NOVEC
        for (int i = 0; i < n; ++i)
            a[idx[i]] = a[idx[i]] + 1;
        acc += a[idx[0]];
    }
    return acc;
}

long long histogram_u8(int* bins, int* data, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        for (int b = 0; b < 256; ++b)
            bins[b] = 0;
        NOVEC
        for (int i = 0; i < n; ++i)
            bins[data[i] & 255] = bins[data[i] & 255] + 1;
        acc += bins[(t + 7) & 255];
    }
    return acc;
}

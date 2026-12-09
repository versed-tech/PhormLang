// Sparse matrix-vector product -- C/C++ equivalent of bench/kernels/spmv.phorm.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long sparse_spmv(int* rowptr, int* col, int* val, int* x, int* y, int rows, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int r = 0;
        while (r < rows) {
            int s = 0;
            int k = rowptr[r];
            int e = rowptr[r + 1];
            NOVEC
            while (k < e) {
                s = s + val[k] * x[col[k]];
                ++k;
            }
            y[r] = s + t;
            ++r;
        }
        acc += (long long)y[t % rows];
        ++t;
    }
    return acc;
}

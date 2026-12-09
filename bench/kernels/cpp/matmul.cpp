// Matmul kernel suite — C/C++ equivalent of bench/kernels/matmul.phorm.
// Five variants (naive, interchange, inter_unroll4, tiled,
// tiled_unroll4) matching the Phorm side line-for-line so the bench
// tool's per-compiler codegen comparison reflects the same source
// shape rather than implementation differences.
//
// Self-contained: header-free (only double / int) -- no STL -- so the
// listing stays focused on the kernel arithmetic.

// MSVC x64 has no flag to disable auto-vectorization; `#pragma loop(no_vector)`
// disables it for the next loop. NOVEC expands to that pragma ONLY under
// -DPHORM_NOVEC (the bench scalar build); it is empty for clang/gcc and for the
// default/vectorized build, so the vectorized columns are unchanged.
// (__pragma lets the directive live in a macro.)
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

// Variant 1: naive triple-loop (i,j,k). Strided B load per inner iter
// — cache-hostile but the regalloc signal is clean.
void naive(double* A, double* B, double* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double acc = 0.0;
            NOVEC
            for (int k = 0; k < n; ++k) {
                acc = acc + A[i*n + k] * B[k*n + j];
            }
            C[i*n + j] = acc;
        }
    }
}

// Variant 2: loop interchange (i,k,j). Hoist `a = A[i][k]`; inner j-
// loop walks unit-stride and adds a*B[k][j] to C[i][j] in place.
void interchange(double* A, double* B, double* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a = A[i*n + k];
            NOVEC
            for (int j = 0; j < n; ++j) {
                C[i*n + j] = C[i*n + j] + a * B[k*n + j];
            }
        }
    }
}

// Variant 3: interchange + 4× inner unroll. Requires n % 4 == 0.
void inter_unroll4(double* A, double* B, double* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a = A[i*n + k];
            int j = 0;
            NOVEC
            while (j < n) {
                int base  = i*n + j;
                int bbase = k*n + j;
                C[base]       = C[base]       + a * B[bbase];
                C[base + 1]   = C[base + 1]   + a * B[bbase + 1];
                C[base + 2]   = C[base + 2]   + a * B[bbase + 2];
                C[base + 3]   = C[base + 3]   + a * B[bbase + 3];
                j = j + 4;
            }
        }
    }
}

// Variant 4: cache-blocked tile + interchange.
void tiled(double* A, double* B, double* C, int n, int Bsize) {
    int B_size = Bsize;
    int i0 = 0;
    while (i0 < n) {
        int j0 = 0;
        while (j0 < n) {
            int k0 = 0;
            while (k0 < n) {
                int i_end = i0 + B_size; if (i_end > n) i_end = n;
                int j_end = j0 + B_size; if (j_end > n) j_end = n;
                int k_end = k0 + B_size; if (k_end > n) k_end = n;
                int i = i0;
                while (i < i_end) {
                    int k = k0;
                    while (k < k_end) {
                        double a = A[i*n + k];
                        int j = j0;
                        NOVEC
                        while (j < j_end) {
                            C[i*n + j] = C[i*n + j] + a * B[k*n + j];
                            j = j + 1;
                        }
                        k = k + 1;
                    }
                    i = i + 1;
                }
                k0 = k0 + B_size;
            }
            j0 = j0 + B_size;
        }
        i0 = i0 + B_size;
    }
}

// Variant 4b: `tiled` with 64-bit index arithmetic (long long: this file is
// header-free). Prices the index width alone against `tiled`.
void tiled64(double* A, double* B, double* C, long long n, long long Bsize) {
    long long B_size = Bsize;
    long long i0 = 0;
    while (i0 < n) {
        long long j0 = 0;
        while (j0 < n) {
            long long k0 = 0;
            while (k0 < n) {
                long long i_end = i0 + B_size; if (i_end > n) i_end = n;
                long long j_end = j0 + B_size; if (j_end > n) j_end = n;
                long long k_end = k0 + B_size; if (k_end > n) k_end = n;
                long long i = i0;
                while (i < i_end) {
                    long long k = k0;
                    while (k < k_end) {
                        double a = A[i*n + k];
                        long long j = j0;
                        NOVEC
                        while (j < j_end) {
                            C[i*n + j] = C[i*n + j] + a * B[k*n + j];
                            j = j + 1;
                        }
                        k = k + 1;
                    }
                    i = i + 1;
                }
                k0 = k0 + B_size;
            }
            j0 = j0 + B_size;
        }
        i0 = i0 + B_size;
    }
}

// Variant 5: tiled + 4× inner unroll. Best pure-source variant.
void tiled_unroll4(double* A, double* B, double* C, int n, int Bsize) {
    int B_size = Bsize;
    int i0 = 0;
    while (i0 < n) {
        int j0 = 0;
        while (j0 < n) {
            int k0 = 0;
            while (k0 < n) {
                int i_end = i0 + B_size; if (i_end > n) i_end = n;
                int j_end = j0 + B_size; if (j_end > n) j_end = n;
                int k_end = k0 + B_size; if (k_end > n) k_end = n;
                int i = i0;
                while (i < i_end) {
                    int k = k0;
                    while (k < k_end) {
                        double a = A[i*n + k];
                        int j = j0;
                        int j_unroll_end = j0 + ((j_end - j0) / 4) * 4;
                        NOVEC
                        while (j < j_unroll_end) {
                            int cbase = i*n + j;
                            int bbase = k*n + j;
                            C[cbase]       = C[cbase]       + a * B[bbase];
                            C[cbase + 1]   = C[cbase + 1]   + a * B[bbase + 1];
                            C[cbase + 2]   = C[cbase + 2]   + a * B[bbase + 2];
                            C[cbase + 3]   = C[cbase + 3]   + a * B[bbase + 3];
                            j = j + 4;
                        }
                        NOVEC
                        while (j < j_end) {
                            C[i*n + j] = C[i*n + j] + a * B[k*n + j];
                            j = j + 1;
                        }
                        k = k + 1;
                    }
                    i = i + 1;
                }
                k0 = k0 + B_size;
            }
            j0 = j0 + B_size;
        }
        i0 = i0 + B_size;
    }
}

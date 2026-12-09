// matmul `interchange` over std::vector<double> -- C++ twin of
// bench/kernels/matmul_arr.phorm, line for line. A reference to a vector carries no
// no-alias fact either, so the references must check at run time as for raw pointers.
#include <vector>

#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long matmul_arr(std::vector<double>& A, std::vector<double>& B, std::vector<double>& C, size_t n) {
    NOVEC
    for (size_t z = 0; z < n * n; ++z) { C[z] = 0.0; }
    for (size_t i = 0; i < n; ++i) {
        size_t row = i * n;
        for (size_t k = 0; k < n; ++k) {
            double a = A[row + k];
            size_t brow = k * n;
            NOVEC
            for (size_t j = 0; j < n; ++j) { C[row + j] = C[row + j] + a * B[brow + j]; }
        }
    }
    return (long long)C[0] + (long long)C[n * n - 1];
}

// The banded solvers -- C/C++ equivalent of bench/kernels/band_solve.phorm: ports of the
// same LAPACK algorithms (DGTSV, DPTTRF / DPTTS2, DGBTF2 / DGBTRS with DTBSV, and the
// interleaved batched ptsv) on the same diagonal-major band storage, line for line with
// scripts/modules/banded.phorm, one right-hand side, column-major.
#include <cmath>

#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

// Where A(i, j) is in a band whose highest stored diagonal is `top`.
static inline long long band_at(long long top, long long ldd, long long i, long long j) {
    return (top - (j - i)) * ldd + i;
}

int gtsv_solve(double* dl, double* d, double* du, double* b, int n) {
    if (n == 0) return 0;
    for (int i = 0; i < n - 1; ++i) {
        if (std::fabs(d[i]) >= std::fabs(dl[i])) {
            if (d[i] == 0.0) return 1;
            const double fact = dl[i] / d[i];
            d[i + 1] = d[i + 1] - fact * du[i];
            b[i + 1] = b[i + 1] - fact * b[i];
            if (i < n - 2) dl[i] = 0.0;
        } else {
            const double fact = d[i] / dl[i];
            d[i] = dl[i];
            const double temp = d[i + 1];
            d[i + 1] = du[i] - fact * temp;
            if (i < n - 2) {
                dl[i] = du[i + 1];
                du[i + 1] = -fact * dl[i];
            }
            du[i] = temp;
            const double t = b[i];
            b[i] = b[i + 1];
            b[i + 1] = t - fact * b[i + 1];
        }
    }
    if (d[n - 1] == 0.0) return 1;
    b[n - 1] = b[n - 1] / d[n - 1];
    if (n > 1) b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    for (int i = n - 3; i >= 0; --i) b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
    return 0;
}

int ptsv_solve(double* d, double* e, double* b, int n) {
    for (int i = 0; i < n - 1; ++i) {
        if (d[i] <= 0.0) return 1;
        const double ei = e[i];
        e[i] = ei / d[i];
        d[i + 1] = d[i + 1] - e[i] * ei;
    }
    if (n > 0 && d[n - 1] <= 0.0) return 1;
    if (n == 1) {
        b[0] = b[0] * (1.0 / d[0]);
        return 0;
    }
    for (int i = 1; i < n; ++i) b[i] = b[i] - b[i - 1] * e[i - 1];
    b[n - 1] = b[n - 1] / d[n - 1];
    for (int i = n - 2; i >= 0; --i) b[i] = b[i] / d[i] - b[i + 1] * e[i];
    return 0;
}

int gbtrf_factor(double* ab, long long* ipiv, int n, int kl, int ku) {
    const long long kv = kl + ku;
    const long long ldd = n;
    for (long long f = ku + 1; f <= kv; ++f) {
        double* fd = ab + (kv - f) * ldd;
        for (long long i = 0; i < (n > f ? n - f : 0); ++i) fd[i] = 0.0;
    }
    long long info = 0;
    long long ju = 0;
    for (long long j = 0; j < n; ++j) {
        const long long km = kl < n - 1 - j ? kl : n - 1 - j;
        long long jp = 0;
        double big = std::fabs(ab[band_at(kv, ldd, j, j)]);
        for (long long k = 1; k <= km; ++k) {
            const double v = std::fabs(ab[band_at(kv, ldd, j + k, j)]);
            if (v > big) { big = v; jp = k; }
        }
        ipiv[j] = j + jp;
        if (ab[band_at(kv, ldd, j + jp, j)] != 0.0) {
            const long long reach = j + ku + jp < n - 1 ? j + ku + jp : n - 1;
            ju = ju > reach ? ju : reach;
            if (jp != 0) {
                for (long long c = j; c <= ju; ++c) {
                    const long long p = band_at(kv, ldd, j + jp, c);
                    const long long q = band_at(kv, ldd, j, c);
                    const double t = ab[p];
                    ab[p] = ab[q];
                    ab[q] = t;
                }
            }
            if (km > 0) {
                const double r = 1.0 / ab[band_at(kv, ldd, j, j)];
                for (long long k = 1; k <= km; ++k) ab[band_at(kv, ldd, j + k, j)] = ab[band_at(kv, ldd, j + k, j)] * r;
                for (long long c = j + 1; c <= ju; ++c) {
                    const double u = ab[band_at(kv, ldd, j, c)];
                    if (u != 0.0) {
                        const double t = -u;
                        for (long long k = 1; k <= km; ++k) {
                            const long long at = band_at(kv, ldd, j + k, c);
                            ab[at] = ab[at] + ab[band_at(kv, ldd, j + k, j)] * t;
                        }
                    }
                }
            }
        } else if (info == 0) {
            info = j + 1;
        }
    }
    return info != 0 ? 1 : 0;
}

// x = U^-1 x, U upper triangular with k superdiagonals in the band (top), unit stride: DTBSV.
static void tbsv_upper_notrans(long long n, long long k, const double* ab, long long top, long long ldd, double* x) {
    for (long long j = n - 1; j >= 0; --j) {
        if (x[j] != 0.0) {
            x[j] = x[j] / ab[band_at(top, ldd, j, j)];
            const double t = x[j];
            const long long lo = j - k > 0 ? j - k : 0;
            for (long long i = j - 1; i >= lo; --i) x[i] = x[i] - t * ab[band_at(top, ldd, i, j)];
        }
    }
}

int gbsv_solve(double* ab, long long* ipiv, double* b, int n, int kl, int ku) {
    if (gbtrf_factor(ab, ipiv, n, kl, ku) != 0) return 1;
    const long long kv = kl + ku;
    const long long ldd = n;
    if (kl > 0) {
        for (long long j = 0; j < n - 1; ++j) {
            const long long lm = kl < n - 1 - j ? kl : n - 1 - j;
            if (ipiv[j] != j) {
                const double t = b[ipiv[j]];
                b[ipiv[j]] = b[j];
                b[j] = t;
            }
            const double bj = b[j];
            if (bj != 0.0) {
                const double t = -bj;
                for (long long k = 1; k <= lm; ++k) b[j + k] = b[j + k] + ab[band_at(kv, ldd, j + k, j)] * t;
            }
        }
    }
    tbsv_upper_notrans(n, kv, ab, kv, ldd, b);
    return 0;
}

int ptsv_batch_solve(double* d, double* e, double* b, long long* info, int n, int m) {
    for (int s = 0; s < m; ++s) info[s] = 0;
    if (n == 0 || m == 0) return 0;
    for (long long i = 0; i < n - 1; ++i) {
        double* di = d + i * m;
        double* dn = d + (i + 1) * m;
        double* ei = e + i * m;
        NOVEC
        for (int s = 0; s < m; ++s) {
            const double p = di[s];
            info[s] = info[s] == 0 && p <= 0.0 ? i + 1 : info[s];
            const double ev = ei[s];
            ei[s] = ev / p;
            dn[s] = dn[s] - ei[s] * ev;
        }
    }
    const double* dl = d + (long long)(n - 1) * m;
    NOVEC
    for (int s = 0; s < m; ++s) info[s] = info[s] == 0 && dl[s] <= 0.0 ? n : info[s];
    if (n == 1) {
        NOVEC
        for (int s = 0; s < m; ++s) b[s] = b[s] * (1.0 / d[s]);
    } else {
        for (long long i = 1; i < n; ++i) {
            double* bi = b + i * m;
            const double* bp = b + (i - 1) * m;
            const double* ep = e + (i - 1) * m;
            NOVEC
            for (int s = 0; s < m; ++s) bi[s] = bi[s] - bp[s] * ep[s];
        }
        double* bl = b + (long long)(n - 1) * m;
        NOVEC
        for (int s = 0; s < m; ++s) bl[s] = bl[s] / dl[s];
        for (long long i = n - 2; i >= 0; --i) {
            double* bi = b + i * m;
            const double* bn = b + (i + 1) * m;
            const double* di = d + i * m;
            const double* ei = e + i * m;
            NOVEC
            for (int s = 0; s < m; ++s) bi[s] = bi[s] / di[s] - bn[s] * ei[s];
        }
    }
    for (int s = 0; s < m; ++s) if (info[s] != 0) return 1;
    return 0;
}

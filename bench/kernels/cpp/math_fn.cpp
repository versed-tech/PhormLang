// Elementwise exp and log over buffers -- C/C++ equivalent of bench/kernels/math_fn.phorm:
// the C library's exp / log (std::exp, std::log), against math's kernels.
#include <cmath>

#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

static long long sixteenths(double v) { return (long long)std::floor(v * 16.0 + 0.5); }

long long exp_f64(const double* x, double* y, int n, int iters) {
    for (int t = 0; t < iters; ++t) {
        const double d = double(t) * 0.0009765625;
        NOVEC
        for (int i = 0; i < n; ++i) y[i] = std::exp(x[i] + d);
    }
    long long acc = 0;
    for (int i = 0; i < n; ++i) acc += sixteenths(y[i]);
    return acc;
}

long long exp_f32(const float* x, float* y, int n, int iters) {
    for (int t = 0; t < iters; ++t) {
        const float d = float(t) * 0.0009765625f;
        NOVEC
        for (int i = 0; i < n; ++i) y[i] = std::exp(x[i] + d);
    }
    long long acc = 0;
    for (int i = 0; i < n; ++i) acc += sixteenths(double(y[i]));
    return acc;
}

long long log_f64(const double* x, double* y, int n, int iters) {
    for (int t = 0; t < iters; ++t) {
        const double d = double(t) * 0.0009765625;
        NOVEC
        for (int i = 0; i < n; ++i) y[i] = std::log(x[i] + d);
    }
    long long acc = 0;
    for (int i = 0; i < n; ++i) acc += sixteenths(y[i]);
    return acc;
}

// The rest of math's CRT replacements: math_fn.phorm's kernels of the same names, the same
// inputs and argument shapes, the C library's function each.
static long long fn_checksum(const double* y, int n) {
    long long acc = 0;
    for (int i = 0; i < n; ++i) acc += sixteenths(y[i]);
    return acc;
}

#define MATH_FN_KERNEL(NAME, EXPR)                                          \
    long long NAME(const double* x, double* y, int n, int iters) {          \
        for (int t = 0; t < iters; ++t) {                                   \
            const double d = double(t) * 0.0009765625;                      \
            NOVEC                                                           \
            for (int i = 0; i < n; ++i) y[i] = EXPR;                        \
        }                                                                   \
        return fn_checksum(y, n);                                           \
    }

MATH_FN_KERNEL(sin_f64,   std::sin(x[i] + d))
MATH_FN_KERNEL(cos_f64,   std::cos(x[i] + d))
MATH_FN_KERNEL(tan_f64,   std::tan(x[i] + d))
MATH_FN_KERNEL(atan_f64,  std::atan(x[i] + d))
MATH_FN_KERNEL(asin_f64,  std::asin((x[i] + d) * 0.0995))
MATH_FN_KERNEL(acos_f64,  std::acos((x[i] + d) * 0.0995))
MATH_FN_KERNEL(atan2_f64, std::atan2(x[i] + d, 1.5 - x[i] * 0.1))
MATH_FN_KERNEL(sinh_f64,  std::sinh(x[i] + d))
MATH_FN_KERNEL(cosh_f64,  std::cosh(x[i] + d))
MATH_FN_KERNEL(tanh_f64,  std::tanh(x[i] + d))
MATH_FN_KERNEL(expm1_f64, std::expm1(x[i] + d))
MATH_FN_KERNEL(log1p_f64, std::log1p((x[i] + d) * 0.09))
MATH_FN_KERNEL(erf_f64,   std::erf((x[i] + d) * 0.5))
MATH_FN_KERNEL(erfc_f64,  std::erfc((x[i] + d) * 0.5 + 1.0))
MATH_FN_KERNEL(log10_f64, std::log10(x[i] + d))
MATH_FN_KERNEL(fmod_f64,  std::fmod(x[i] + d, 0.7183))

// The f32 forms: the C library's float function each (std::sin(float) is sinf).
static long long fn_checksum_f(const float* y, int n) {
    long long acc = 0;
    for (int i = 0; i < n; ++i) acc += sixteenths(double(y[i]));
    return acc;
}

#define MATH_FN_KERNEL_F(NAME, EXPR)                                        \
    long long NAME(const float* x, float* y, int n, int iters) {            \
        for (int t = 0; t < iters; ++t) {                                   \
            const float d = float(t) * 0.0009765625f;                       \
            NOVEC                                                           \
            for (int i = 0; i < n; ++i) y[i] = EXPR;                        \
        }                                                                   \
        return fn_checksum_f(y, n);                                         \
    }

MATH_FN_KERNEL_F(sin_f32, std::sin(x[i] + d))
MATH_FN_KERNEL_F(cos_f32, std::cos(x[i] + d))
MATH_FN_KERNEL_F(tan_f32, std::tan(x[i] + d))
MATH_FN_KERNEL_F(atan_f32, std::atan(x[i] + d))
MATH_FN_KERNEL_F(asin_f32, std::asin((x[i] + d) * 0.0995f))
MATH_FN_KERNEL_F(acos_f32, std::acos((x[i] + d) * 0.0995f))
MATH_FN_KERNEL_F(atan2_f32, std::atan2(x[i] + d, 1.5f - x[i] * 0.1f))
MATH_FN_KERNEL_F(sinh_f32, std::sinh(x[i] + d))
MATH_FN_KERNEL_F(cosh_f32, std::cosh(x[i] + d))
MATH_FN_KERNEL_F(tanh_f32, std::tanh(x[i] + d))
MATH_FN_KERNEL_F(expm1_f32, std::expm1(x[i] + d))
MATH_FN_KERNEL_F(log1p_f32, std::log1p((x[i] + d) * 0.09f))
MATH_FN_KERNEL_F(erf_f32,   std::erf((x[i] + d) * 0.5f))
MATH_FN_KERNEL_F(erfc_f32,  std::erfc((x[i] + d) * 0.5f + 1.0f))
MATH_FN_KERNEL_F(log10_f32, std::log10(x[i] + d))   // called on lx, as log10_f64
MATH_FN_KERNEL_F(fmod_f32, std::fmod(x[i] + d, 0.7183f))

long long pow_f32(const float* lx, const float* x, float* y, int n, int iters) {
    for (int t = 0; t < iters; ++t) {
        const float d = float(t) * 0.0009765625f;
        NOVEC
        for (int i = 0; i < n; ++i) y[i] = std::pow(lx[i] + d, x[i] * 0.03f);   // math_fn.phorm's range note
    }
    return fn_checksum_f(y, n);
}

long long pow_f64(const double* lx, const double* x, double* y, int n, int iters) {
    for (int t = 0; t < iters; ++t) {
        const double d = double(t) * 0.0009765625;
        NOVEC
        for (int i = 0; i < n; ++i) y[i] = std::pow(lx[i] + d, x[i] * 0.3);
    }
    return fn_checksum(y, n);
}

long long log_f32(const float* x, float* y, int n, int iters) {
    for (int t = 0; t < iters; ++t) {
        const float d = float(t) * 0.0009765625f;
        NOVEC
        for (int i = 0; i < n; ++i) y[i] = std::log(x[i] + d);
    }
    long long acc = 0;
    for (int i = 0; i < n; ++i) acc += sixteenths(double(y[i]));
    return acc;
}

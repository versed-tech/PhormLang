/* The C twin of arith.phorm, built by bench/aot_size.phorm as a shared library. */
#if defined(_WIN32)
#  define EXPORT __declspec(dllexport)
#else
#  define EXPORT __attribute__((visibility("default")))
#endif

EXPORT long long add(long long a, long long b) { return a + b; }

EXPORT double dot3(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

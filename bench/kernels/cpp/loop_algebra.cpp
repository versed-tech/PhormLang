// Loop-algebra kernels -- C/C++ equivalent of bench/kernels/loop_algebra.phorm.
// Line-for-line: a triangular nest, an iterative Horner, a closed-form sum, and
// an iterative Euclid. Three of the four are iterative twins of `recur`'s TRE
// kernels, so a difference against those isolates TRE quality from loop quality.
//
// READING THE NUMBERS: iter_sum_n has a closed form (n*(n-1)/2) and
// triangular_nest has one too, so an engine with closed-form loop reduction
// deletes the loop and reads ~0us while one without it runs every iteration.
// That is an ANALYSIS gap, not instruction selection -- the same caveat that
// applies to nested_ct, and the reason both are here rather than only one.
// iter_gcd is the clean instruction-selection row of the four: its trip count
// is data-dependent, so nothing can be unrolled or reduced.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long triangular_nest(int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = 0;
        for (int i = 0; i < n; ++i)
            NOVEC
            for (int j = 0; j < i; ++j)
                s = s + i * 8 + j + t;
        acc += s;
    }
    return acc;
}

long long poly_eval_iter(int* coeff, int deg, int x, int iters) {
    long long ck = 0;
    for (int t = 0; t < iters; ++t) {
        int acc = coeff[0] + t;
        NOVEC
        for (int i = 1; i <= deg; ++i)
            acc = acc * x + coeff[i];
        ck += acc;
    }
    return ck;
}

long long iter_sum_n(int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = t;
        NOVEC
        for (int i = 0; i < n; ++i)
            s = s + i;
        acc += s;
    }
    return acc;
}

long long iter_gcd(int reps, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        for (int k = 0; k < reps; ++k) {
            int a = 1071 + k + t;
            int b = 462 + k;
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            acc += a;
        }
    }
    return acc;
}

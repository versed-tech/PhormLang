// single_call kernel — C/C++ equivalent of bench/kernels/single_call.phorm.
// Matches the Phorm side line-for-line: three single-leaf-call wrappers driven
// by a loop-carried chain. At -O2 clang/msvc inline both the wrapper and the
// leaf, so the hot loop is straight-line -- the reference Phorm matches once the
// single-call bonus (inline-single-call) fires. Header-free: Phorm i64
// maps to the built-in long long on x86-64.

static int leaf_a(int x) { return x * 3 + 1; }
static int leaf_b(int x) { return x ^ (x << 3); }
static int leaf_c(int x) { return (x >> 1) + 7; }

static int wrap_a(int x) { return leaf_a(x); }
static int wrap_b(int x) { return leaf_b(x); }
static int wrap_c(int x) { return leaf_c(x); }

long long single_call(int iters) {
    int t = 1;
    long long acc = 0;
    for (int i = 0; i < iters; ++i) {
        t = wrap_a(t);
        t = wrap_b(t);
        t = wrap_c(t);
        acc = acc + (long long)t;
    }
    return acc;
}

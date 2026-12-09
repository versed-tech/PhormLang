// inline_leaves kernel -- C/C++ equivalent of bench/kernels/inline_leaves.phorm.
// Matches the Phorm side line-for-line: three small leaf helpers called in a hot
// loop. At -O2 every compiler here inlines them into `bench`, leaving no call at
// all, so the comparison is about inlining, the strength reduction of the
// arithmetic that survives, and the `acc +=` accumulator chain.
//
// The kernel that measures a call which actually SURVIVES is
// bench/kernels/call_overhead.{phorm,cpp}.
// Header-free: Phorm i64 maps to the built-in long long on x86-64.

static int add1(int a, int b) { return a + b; }
static int mul2(int x) { return x * 2 + 1; }
static int mix3(int x) { return (x ^ (x << 3)) + 7; }

long long bench(int iters) {
    long long acc = 0;
    for (int i = 0; i < iters; ++i) {
        int t = add1(i, 3);
        t = mul2(t);
        t = mix3(t);
        acc = acc + (long long)t;
    }
    return acc;
}

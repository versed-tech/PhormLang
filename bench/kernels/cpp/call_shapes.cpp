// Call shapes -- C/C++ equivalent of bench/kernels/call_shapes.phorm.
// The helpers are `static` (module-private on the Phorm side), so each compiler
// decides inlining and tail calls itself.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

static int is_odd(int n);

static int is_even(int n) {
    if (n == 0) { return 1; }
    return is_odd(n - 1);
}

static int is_odd(int n) {
    if (n == 0) { return 0; }
    return is_even(n - 1);
}

long long mutual_even_odd(int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        acc += (long long)is_even(n - t % 8) + (long long)t;
        ++t;
    }
    return acc;
}

static int leaf_a(int x) { return x + 3; }
static int leaf_b(int x) { return x * 5; }
static int leaf_c(int x) { return x ^ 90; }
static int leaf_d(int x) { return x >> 1; }
static int leaf_e(int x) { return x - 7; }
static int leaf_f(int x) { return x & 1048575; }
static int leaf_g(int x) { return x * x; }
static int leaf_h(int x) { return x | 17; }

long long many_leaves(int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int s = t;
        int i = 0;
        NOVEC
        while (i < n) {
            s = leaf_h(leaf_g(leaf_f(leaf_e(leaf_d(leaf_c(leaf_b(leaf_a(s + i))))))));
            ++i;
        }
        acc += (long long)s;
        ++t;
    }
    return acc;
}

static long long tree_sum(int* left, int* right, int* val, int node, int bias) {
    if (node < 0) { return 0; }
    return (long long)(val[node] + bias) + tree_sum(left, right, val, left[node], bias) +
           tree_sum(left, right, val, right[node], bias);
}

long long tree_sum_ptr(int* left, int* right, int* val, int root, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        acc += tree_sum(left, right, val, root, t % 8);
        ++t;
    }
    return acc;
}

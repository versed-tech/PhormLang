// Fibonacci kernel suite — C/C++ equivalent of bench/kernels/fib.phorm.
// Two variants matching the Phorm side line-for-line.
// Header-free: the kernels use only plain int.

int fib_rec(int n) {
    if (n < 2) { return n; }
    return fib_rec(n - 1) + fib_rec(n - 2);
}

int fib_iter(int n) {
    int a = 0;
    int b = 1;
    int i = 0;
    while (i < n) {
        int t = a + b;
        a = b;
        b = t;
        ++i;
    }
    return a;
}

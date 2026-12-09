// Recursion-shape kernel suite -- C/C++ equivalent of bench/kernels/recur.phorm.
// Line-for-line; header-free (plain int / double / pointer only).
//
// See the .phorm for what each shape is testing. Against clang 22.1.0
// (`clang++ -O2 -fno-vectorize -fno-slp-vectorize -S`): it loops tre_gcd /
// tre_fact / tre_walk, reduces tre_sum to a CLOSED FORM (TRE -> SCEV ->
// dead-loop deletion, no loop at all), and REFUSES tre_horner, tre_fp,
// tre_sub, tre_escape.
//
// GCC does NOT refuse tre_sub. It carries a SIGNED accumulator (`imul eax,r13d
// ; neg r13d`) so one frame consumes two levels and a single call remains;
// Phorm does the same. The .phorm header records why the shape
// reads as impossible and is not -- do not move tre_sub back under the NEGATIVE
// controls on the strength of "subtraction is not associative".

// ---- POSITIVE ---------------------------------------------------------------

int tre_sum(int n, int acc) {
    if (n == 0) { return acc; }
    return tre_sum(n - 1, acc + n);
}

int tre_gcd(int a, int b) {
    if (b == 0) { return a; }
    return tre_gcd(b, a % b);
}

// u64, NOT int: the product wraps at this depth. Wrapping is DEFINED in
// Phorm but UB for signed int in C++, so an `int` version would have the
// two sides running different programs. Unsigned wrap is defined in both.
unsigned long long tre_fact(int n) {
    if (n <= 1) { return 1ULL; }
    return (unsigned long long)n * tre_fact(n - 1);
}

unsigned long long tre_horner(int n) {
    if (n == 0) { return 1ULL; }
    return 3ULL + 5ULL * tre_horner(n - 1);
}

void tre_walk(int* p, int lo, int hi) {
    if (lo >= hi) { return; }
    p[lo] = p[lo] + 1;
    tre_walk(p, lo + 1, hi);
}

// ---- NEGATIVE CONTROLS ------------------------------------------------------

double tre_fp(int n) {
    if (n < 2) { return 1.0; }
    return tre_fp(n - 1) + tre_fp(n - 2);
}

int tre_sub(int n) {
    if (n < 2) { return n; }
    return tre_sub(n - 1) - tre_sub(n - 2);
}

int tre_escape(int n, int* out) {
    int local = n;
    if (n == 0) { return 0; }
    out[0] = local;
    return tre_escape(n - 1, &local);
}

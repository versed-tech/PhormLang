// shuffle kernel — C/C++ equivalent of bench/kernels/shuffle.phorm.
// Matches the Phorm `rot8` line-for-line: an 8-way cyclic rotation of
// loop-carried values with one tiny XOR per iteration, so the hot loop is
// dominated by register-to-register moves (the move-throughput signal).
// Header-free: Phorm i64 maps to the built-in long long on x86-64.

long long rot8(int iters) {
    long long a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5, a5 = 6, a6 = 7, a7 = 8;
    for (int i = 0; i < iters; ++i) {
        long long t = a0 ^ a7;
        a0 = a1; a1 = a2; a2 = a3; a3 = a4;
        a4 = a5; a5 = a6; a6 = a7; a7 = t;
    }
    return a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
}

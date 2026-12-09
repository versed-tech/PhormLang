// int_alu_mix kernel — C/C++ equivalent of bench/kernels/int_alu_mix.phorm.
// Matches the Phorm `mix` line-for-line: a PRNG-style integer ALU mix
// (mul/xor/shift) plus a data-dependent parity branch. Register-resident.
// Header-free: Phorm i64/u64 map to the built-in (unsigned) long long on x86-64.

long long mix(int iters) {
    long long acc = 0;
    unsigned long long s = 0x12345;
    for (int i = 0; i < iters; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        unsigned long long x = s ^ (s >> 29);
        x = x * 13787848793156543929ULL;
        x = x ^ (x >> 27);
        if ((x & 1ULL) == 0ULL) {
            acc = acc + (long long)(x & 65535ULL);
        } else {
            acc = acc - (long long)((x >> 16) & 255ULL);
        }
    }
    return acc;
}

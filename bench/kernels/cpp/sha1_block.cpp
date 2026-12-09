// SHA-1 _block kernel -- C/C++ equivalent of
// bench/kernels/sha1_block.phorm. Same algorithm, same shape, so the
// reference compilers (gcc, clang, msvc) produce comparable codegen
// the bench tool can hold up next to Phorm's JIT output.
//
// Conventions for bench C/C++ sources:
//   - Header-free: uint32_t / uint8_t map to the built-in unsigned int /
//     unsigned char on x86-64 — no <cstdint>, no STL boilerplate.
//   - Target function named `_block` to match the Phorm kernel.
//   - One translation unit, no main(); the native harness links it.

static inline unsigned int rotl32(unsigned int x, int n) {
    return (x << n) | (x >> (32 - n));
}

void _block(unsigned int* h, const unsigned char* p) {
    unsigned int w[80];
    unsigned int* wp = &w[0];
    const unsigned char* bp = p;
    for (int i = 0; i < 16; ++i) {
        *wp = (unsigned(bp[0]) << 24) | (unsigned(bp[1]) << 16)
            | (unsigned(bp[2]) <<  8) |  unsigned(bp[3]);
        ++wp;
        bp += 4;
    }
    for (int i = 16; i < 80; ++i) {
        w[i] = rotl32(w[i-3] ^ w[i-8] ^ w[i-14] ^ w[i-16], 1);
    }
    unsigned int a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; ++i) {
        unsigned int f, k;
        if      (i < 20) { f = (b & c) ^ ((~b) & d);          k = 0x5A827999; }
        else if (i < 40) { f = b ^ c ^ d;                     k = 0x6ED9EBA1; }
        else if (i < 60) { f = (b & c) ^ (b & d) ^ (c & d);   k = 0x8F1BBCDC; }
        else             { f = b ^ c ^ d;                     k = 0xCA62C1D6; }
        unsigned int t = rotl32(a, 5) + f + e + k + w[i];
        e = d; d = c; c = rotl32(b, 30); b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
}

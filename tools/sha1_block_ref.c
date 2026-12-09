// SHA-1 single-block transform — reference C source for the JIT-vs-GCC
// codegen comparison driven by tools/compare_sha1_jit.bat. Mirrors the
// algorithm in scripts/sha1_bench.phorm one-to-one (FIPS 180-4 80-round
// inner loop with the four `f` selectors and rotl(a,5) / rotl(b,30) /
// rotl(_, 1) message-schedule expansion).
//
// Compile on godbolt with -O2 (or higher) to see what an industry x86-64
// codegen does for the same source the JIT is emitting, so we can read
// the diff and turn each gap into a peephole or codegen improvement.

#include <stdint.h>
#include <stddef.h>

static inline uint32_t rotl(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

void sha1_block(uint32_t *h, const uint8_t *p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        size_t b = (size_t)i * 4;
        w[i] = ((uint32_t)p[b]     << 24) | ((uint32_t)p[b + 1] << 16)
             | ((uint32_t)p[b + 2] <<  8) |  (uint32_t)p[b + 3];
    }
    for (int i = 16; i < 80; i++) {
        w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20)      { f = (b & c) ^ ((~b) & d);        k = 0x5A827999u; }
        else if (i < 40) { f = b ^ c ^ d;                   k = 0x6ED9EBA1u; }
        else if (i < 60) { f = (b & c) ^ (b & d) ^ (c & d); k = 0x8F1BBCDCu; }
        else             { f = b ^ c ^ d;                   k = 0xCA62C1D6u; }
        uint32_t t = rotl(a, 5) + f + e + k + w[i];
        e = d; d = c; c = rotl(b, 30); b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
}

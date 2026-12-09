// Byte-shuffling idioms -- C/C++ equivalent of bench/kernels/bytes_peep.phorm.
// Line-for-line: a byte swap, a little-endian pack and its inverse, each spelled
// as shifts, masks and ors so the row measures whether the compiler recognises
// the one instruction it denotes (bswap / a 32-bit load / a 32-bit store).
//
// Written out by hand ON PURPOSE rather than as _byteswap_ulong / memcpy: an
// intrinsic hands the compiler the answer, and the row would stop measuring the
// recognizer the Phorm column depends on.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long bswap_buffer(unsigned int* dst, unsigned int* src, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        unsigned int k = (unsigned int)t;
        int i = 0;
        NOVEC
        while (i < n) {
            unsigned int v = src[i] ^ k;
            dst[i] = (v >> 24) | ((v >> 8) & 0xFF00) | ((v << 8) & 0xFF0000) | (v << 24);
            ++i;
        }
        acc += (long long)dst[t % n];
        ++t;
    }
    return acc;
}

long long pack_bytes(unsigned int* dst, unsigned char* src, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        unsigned int k = (unsigned int)t;
        int i = 0;
        NOVEC
        while (i < n) {
            unsigned char* p = src + (i * 4);
            unsigned int v = (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
            dst[i] = v ^ k;
            ++i;
        }
        acc += (long long)dst[t % n];
        ++t;
    }
    return acc;
}

long long unpack_bytes(unsigned char* dst, unsigned int* src, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        unsigned int k = (unsigned int)t;
        int i = 0;
        NOVEC
        while (i < n) {
            unsigned int v = src[i] ^ k;
            unsigned char* p = dst + (i * 4);
            p[0] = (unsigned char)v;
            p[1] = (unsigned char)(v >> 8);
            p[2] = (unsigned char)(v >> 16);
            p[3] = (unsigned char)(v >> 24);
            ++i;
        }
        acc += (long long)dst[t % (n * 4)];
        ++t;
    }
    return acc;
}

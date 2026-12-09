// Text-scanning kernels -- C/C++ equivalent of bench/kernels/parse_lite.phorm.
// Line-for-line: a decimal-number summer (mul-add recurrence reset at every
// separator) and a token counter (two nested whitespace skip loops).
//
// The character tests are written out rather than calling isdigit / isspace:
// those are locale-aware library calls on every engine here, and the row would
// measure the C runtime instead of the loop.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long atoi_loop(unsigned char* s, int len, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        long long sum = 0;
        int v = 0;
        int i = t % 8;
        NOVEC
        while (i < len) {
            int c = (int)s[i];
            if (c >= 48 && c <= 57) {
                v = v * 10 + (c - 48);
            } else {
                sum += (long long)v;
                v = 0;
            }
            ++i;
        }
        sum += (long long)v;
        acc += sum;
        ++t;
    }
    return acc;
}

long long ws_skip(unsigned char* s, int len, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int words = 0;
        int i = t % 8;
        while (i < len) {
            NOVEC
            while (i < len && (s[i] == 32 || s[i] == 9 || s[i] == 10 || s[i] == 13)) { ++i; }
            if (i < len) { ++words; }
            NOVEC
            while (i < len && s[i] != 32 && s[i] != 9 && s[i] != 10 && s[i] != 13) { ++i; }
        }
        acc += (long long)words;
        ++t;
    }
    return acc;
}

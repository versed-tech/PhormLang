// String-find kernel -- C/C++ equivalent of bench/kernels/strfind.phorm.
// Naive O(n*m) substring search over (char*, int) pairs. Header-free.

int s_find(char* h, int hlen, char* n, int nlen) {
    if (nlen == 0) { return 0; }
    if (nlen > hlen) { return -1; }
    int last = hlen - nlen;
    for (int i = 0; i < last + 1; ++i) {
        int j = 0;
        while (j < nlen && h[i + j] == n[j]) { ++j; }
        if (j == nlen) { return i; }
    }
    return -1;
}

// The haystack is shortened by `it & 7` per call: s_find is pure, so with
// invariant arguments gcc runs it ONCE and multiplies (a 218x "win").
// Must stay IDENTICAL to bench/kernels/strfind.phorm.
long long s_find_all_misses(char* h, int hlen, char* n, int nlen, int iters) {
    long long sum = 0;
    for (int it = 0; it < iters; ++it) {
        sum = sum + (long long)s_find(h, hlen - (it & 7), n, nlen);
    }
    return sum;
}
// Scanning kernels -- C/C++ equivalent of bench/kernels/byte_scan.phorm.
// Line-for-line: a counted loop with a data-dependent break (early_exit_scan),
// the same shape at byte width (memchr_scalar), and a sentinel loop with no
// bound at all (strlen_scalar).
//
// READING THE NUMBERS: `strfind` already covers "run the whole haystack"; these
// three cover LEAVING a loop early, which is the case where the trip count is
// not computable. So the interesting comparison inside the group is
// strlen_scalar against the other two -- a compiler that leans on the loop
// bound has nothing to lean on there.
//
// Written as an explicit index loop rather than a call to memchr/strlen ON
// PURPOSE. Every one of these engines lowers those to a hand-written SIMD
// routine in its own runtime, which would make the row a libc benchmark and not
// a codegen one, and would not be comparable with the Phorm column at all.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long early_exit_scan(int* a, int n, int thr, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int want = thr - (t % 8);
        int hit = n;
        NOVEC
        for (int i = 0; i < n; ++i) {
            if (a[i] > want) { hit = i; break; }
        }
        acc += hit;
    }
    return acc;
}

long long memchr_scalar(unsigned char* b, int n, int c, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int want = c + (t % 8);
        int hit = -1;
        NOVEC
        for (int i = 0; i < n; ++i) {
            if (b[i] == want) { hit = i; break; }
        }
        acc += hit;
    }
    return acc;
}

long long strlen_scalar(unsigned char* s, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        unsigned char* p = s + (t % 8);
        int len = 0;
        while (p[len] != 0) ++len;
        acc += len;
    }
    return acc;
}

// The three SHORT rows: inputs of 0 to 15 bytes, so the way into the loop is what is timed.
long long strlen_short(unsigned char* s, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int pos = t % 8;
        while (pos < n) {
            unsigned char* p = s + pos;
            int len = 0;
            NOVEC
            while (p[len] != 0) ++len;
            acc += len;
            pos += len + 1;
        }
    }
    return acc;
}

long long memchr_short(unsigned char* b, int n, int m, int c, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int want = c + (t % 8);
        for (int rec = 0; rec + m <= n; rec += m) {
            unsigned char* p = b + rec;
            int hit = -1;
            NOVEC
            for (int i = 0; i < m; ++i) {
                if (p[i] == want) { hit = i; break; }
            }
            acc += hit;
        }
    }
    return acc;
}

#if defined(_MSC_VER) && !defined(__clang__)
#  define NOINLINE __declspec(noinline)
#else
#  define NOINLINE __attribute__((noinline))
#endif

NOINLINE int slen(unsigned char* p) {
    int len = 0;
    NOVEC
    while (p[len] != 0) ++len;
    return len;
}
long long slen_call_short(unsigned char* s, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int pos = t % 8;
        while (pos < n) {
            int len = slen(s + pos);
            acc += len;
            pos += len + 1;
        }
    }
    return acc;
}

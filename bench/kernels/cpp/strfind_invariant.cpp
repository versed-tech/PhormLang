// strfind_invariant -- C/C++ equivalent of bench/kernels/strfind_invariant.phorm.
//
// strfind with the pure search called `iters` times with INVARIANT
// arguments. gcc hoists the call and runs ONE search
// (`call s_find_inv ; imul iters`), so this row measures that transform, not
// searching. The search is a deliberate copy in its own file: gcc hoists only
// while the search stays an out-of-line call with a single caller here -- with a
// second caller in the same file it inlines the search into the loop and hoists
// nothing. Header-free.

int s_find_inv(char* h, int hlen, char* n, int nlen) {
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

long long s_find_repeat_invariant(char* h, int hlen, char* n, int nlen, int iters) {
    long long sum = 0;
    for (int it = 0; it < iters; ++it) {
        sum = sum + (long long)s_find_inv(h, hlen, n, nlen);
    }
    return sum;
}

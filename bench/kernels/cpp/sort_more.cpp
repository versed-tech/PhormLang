// Sorting building blocks -- C/C++ equivalent of bench/kernels/sort_more.phorm.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long merge_pass(int* a, int na, int* b, int nb, int* out, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int i = 0;
        int j = 0;
        int k = 0;
        while (i < na && j < nb) {
            if (a[i] <= b[j]) {
                out[k] = a[i];
                ++i;
            } else {
                out[k] = b[j];
                ++j;
            }
            ++k;
        }
        NOVEC
        while (i < na) {
            out[k] = a[i];
            ++i;
            ++k;
        }
        NOVEC
        while (j < nb) {
            out[k] = b[j];
            ++j;
            ++k;
        }
        acc += (long long)out[(t * 131) % k] + (long long)t;
        ++t;
    }
    return acc;
}

long long counting_sort_u8(unsigned char* in, int n, unsigned char* out, int* count, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int v = 0;
        NOVEC
        while (v < 256) {
            count[v] = 0;
            ++v;
        }
        int i = 0;
        while (i < n) {
            int b = in[i];
            count[b] = count[b] + 1;
            ++i;
        }
        int run = 0;
        v = 0;
        while (v < 256) {
            int c = count[v];
            count[v] = run;
            run = run + c;
            ++v;
        }
        i = 0;
        while (i < n) {
            int b = in[i];
            out[count[b]] = (unsigned char)b;
            count[b] = count[b] + 1;
            ++i;
        }
        acc += (long long)out[(t * 977) % n] + (long long)t;
        ++t;
    }
    return acc;
}

// Control-flow kernels -- C/C++ equivalent of bench/kernels/branch_shapes.phorm.
// Line-for-line: a data-dependent diamond (binary_search), a carried branch
// target (state_machine), and a tiny opcode switch (interp_dispatch).
//
// READING THE NUMBERS: the corpus' other branchy kernels are branchy
// incidentally and are each dominated by their payload (qsort's swap, hmap's
// hash, strfind's byte compare). These three have almost no payload, so the row
// IS the control flow. binary_search is where if-conversion / cmov shows up,
// state_machine is jump-threading across blocks, interp_dispatch is switch
// lowering -- jump table against compare chain. switch_const and switch_work are
// eight dense cases each: arms that only pick a constant (a table load), and arms
// that do work on a carried value (a jump table).
//
// The opcode set and the state count are deliberately tiny: a large switch
// would measure the jump table and the I-cache instead of the dispatch.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long binary_search(int* a, int n, int* keys, int nk, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        for (int k = 0; k < nk; ++k) {
            int lo = 0, hi = n - 1, found = -1;
            while (lo <= hi) {
                int mid = lo + (hi - lo) / 2;
                if (a[mid] == keys[k]) { found = mid; break; }
                if (a[mid] < keys[k]) lo = mid + 1; else hi = mid - 1;
            }
            acc += found;
        }
    }
    return acc;
}

long long state_machine(unsigned char* input, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int st = 0, count = 0;
        NOVEC
        for (int i = 0; i < n; ++i) {
            int c = input[i];
            if (st == 0) {
                if (c < 64) st = 1; else st = 2;
            } else if (st == 1) {
                if (c < 128) st = 2; else { st = 3; ++count; }
            } else if (st == 2) {
                if (c < 192) st = 3; else { st = 0; ++count; }
            } else {
                if (c < 32) st = 0; else st = 1;
            }
        }
        acc += count;
    }
    return acc;
}

long long interp_dispatch(unsigned char* prog, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int r0 = t, r1 = 1, r2 = 2, r3 = 3;
        for (int i = 0; i + 2 < n; i += 3) {
            int op = prog[i] & 3;
            int d = prog[i + 1] & 3;
            int sidx = prog[i + 2] & 3;
            int sv = 0;
            if (sidx == 0) sv = r0;
            else if (sidx == 1) sv = r1;
            else if (sidx == 2) sv = r2;
            else sv = r3;
            int res = 0;
            switch (op) {
            case 0: res = sv + 1; break;
            case 1: res = sv - 1; break;
            case 2: res = sv ^ 85; break;
            default: res = sv + sv; break;
            }
            if (d == 0) r0 = res;
            else if (d == 1) r1 = res;
            else if (d == 2) r2 = res;
            else r3 = res;
        }
        acc += r0 + r1 + r2 + r3;
    }
    return acc;
}

long long switch_const(unsigned char* prog, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int sum = t;
        NOVEC
        for (int i = 0; i < n; ++i) {
            int op = prog[i] & 7;
            int v = 0;
            switch (op) {
            case 0: v = 11; break;
            case 1: v = 23; break;
            case 2: v = 37; break;
            case 3: v = 41; break;
            case 4: v = 59; break;
            case 5: v = 61; break;
            case 6: v = 73; break;
            case 7: v = 89; break;
            default: v = 3; break;
            }
            sum += v;
        }
        acc += sum;
    }
    return acc;
}

long long switch_work(unsigned char* prog, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int r = t;
        for (int i = 0; i < n; ++i) {
            int b = prog[i];
            int op = b & 7;
            int v = b >> 3;
            switch (op) {
            case 0: r += v; break;
            case 1: r -= v; break;
            case 2: r ^= v; break;
            case 3: r += r >> 3; break;
            case 4: r = r * 3 + 1; break;
            case 5: r |= v; break;
            case 6: r = (int)((unsigned)r << 1) ^ v; break;
            default: r = v - r; break;
            }
        }
        acc += r;
    }
    return acc;
}

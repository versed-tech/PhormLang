// Hash-map kernel, UNSIGNED variant -- C/C++ equivalent of
// bench/kernels/hmap_u.phorm. Line-for-line the same as hmap.cpp with the hash
// and probe index in `unsigned` rather than `int`.
//
// The pair exists to separate a LANGUAGE SEMANTICS difference from codegen
// quality. On the SIGNED kernel gcc and clang delete the `if (h < 0)` guard by
// assuming `k * 31` cannot signed-overflow -- undefined behaviour Phorm does not
// have (`-fwrapv` restores the guard and the `movslq`; MSVC never takes it).
// Here there is no signed overflow to assume and no negative index to guard, so
// every column is compiling the same thing and the comparison is codegen.
// Header-free.

static unsigned _hash_u(unsigned k) {
    unsigned h = k * 31u;
    h = (h ^ (h >> 13)) * 17u;
    return h ^ (h >> 7);
}

void hmap_u_insert_n(int* keys, int* vals, unsigned char* used, int cap, int n) {
    unsigned mask = (unsigned)cap - 1u;
    for (int k = 0; k < n; ++k) {
        unsigned h = _hash_u((unsigned)k) & mask;
        while (true) {
            if (used[h] == 0) {
                used[h] = 1;
                keys[h] = k;
                vals[h] = k * 7 + 1;
                break;
            }
            if (keys[h] == k) {
                vals[h] = k * 7 + 1;
                break;
            }
            h = (h + 1u) & mask;
        }
    }
}

long long hmap_u_lookup_sum(int* keys, int* vals, unsigned char* used, int cap, int n) {
    unsigned mask = (unsigned)cap - 1u;
    long long sum = 0;
    for (int k = 0; k < n; ++k) {
        unsigned h = _hash_u((unsigned)k) & mask;
        while (true) {
            if (used[h] == 0) { break; }
            if (keys[h] == k) { sum = sum + (long long)vals[h]; break; }
            h = (h + 1u) & mask;
        }
    }
    return sum;
}

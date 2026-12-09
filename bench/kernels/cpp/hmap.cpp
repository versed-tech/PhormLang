// Hash-map kernel -- C/C++ equivalent of bench/kernels/hmap.phorm.
// Line-for-line open-addressing int->int with linear probing over
// caller-allocated parallel arrays. Header-free.

static int _hash(int k) {
    int h = k * 31;
    h = (h ^ (h >> 13)) * 17;
    return h ^ (h >> 7);
}

void hmap_insert_n(int* keys, int* vals, unsigned char* used, int cap, int n) {
    int mask = cap - 1;
    for (int k = 0; k < n; ++k) {
        int h = _hash(k) & mask;
        if (h < 0) { h = -h & mask; }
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
            h = (h + 1) & mask;
        }
    }
}

long long hmap_lookup_sum(int* keys, int* vals, unsigned char* used, int cap, int n) {
    int mask = cap - 1;
    long long sum = 0;
    for (int k = 0; k < n; ++k) {
        int h = _hash(k) & mask;
        if (h < 0) { h = -h & mask; }
        while (true) {
            if (used[h] == 0) { break; }
            if (keys[h] == k) { sum = sum + (long long)vals[h]; break; }
            h = (h + 1) & mask;
        }
    }
    return sum;
}

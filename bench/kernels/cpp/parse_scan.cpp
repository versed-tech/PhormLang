// Text scans -- C/C++ equivalent of bench/kernels/parse_scan.phorm.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

long long csv_split_count(unsigned char* text, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int fields = 1;
        int lines = 0;
        long long sum = 0;
        int i = 0;
        NOVEC
        while (i < n) {
            int c = text[i];
            if (c == 44) {
                ++fields;
            } else if (c == 10) {
                sum += (long long)(fields * (lines % 7 + 1));
                fields = 1;
                ++lines;
            }
            ++i;
        }
        acc += sum + (long long)lines + (long long)t;
        ++t;
    }
    return acc;
}

long long line_hash(unsigned char* text, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        long long sum = (long long)t;
        int i = 0;
        while (i < n) {
            unsigned int h = 2166136261u;
            NOVEC
            while (i < n && text[i] != 10) {
                h = (h ^ (unsigned int)text[i]) * 16777619u;
                ++i;
            }
            sum += (long long)h;
            ++i;
        }
        acc += sum;
        ++t;
    }
    return acc;
}

long long utf8_validate_ascii(unsigned char* text, int n, int iters) {
    long long acc = 0;
    int t = 0;
    while (t < iters) {
        int valid = 0;
        int bad = 0;
        int i = 0;
        NOVEC
        while (i < n) {
            int c = text[i];
            if (c < 128) {
                ++valid;
                ++i;
            } else {
                int need = 0;
                if (c >= 194 && c <= 223) { need = 1; }
                else if (c >= 224 && c <= 239) { need = 2; }
                else if (c >= 240 && c <= 244) { need = 3; }
                if (need == 0 || i + need >= n) {
                    ++bad;
                    ++i;
                } else {
                    int ok = 1;
                    int k = 1;
                    while (k <= need) {
                        if ((text[i + k] & 192) != 128) { ok = 0; }
                        ++k;
                    }
                    if (ok == 1) {
                        ++valid;
                        i += need + 1;
                    } else {
                        ++bad;
                        ++i;
                    }
                }
            }
        }
        acc += (long long)valid * 3 + (long long)bad + (long long)t;
        ++t;
    }
    return acc;
}

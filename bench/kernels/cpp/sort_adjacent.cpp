// Sorting kernels beside qsort -- C/C++ equivalent of bench/kernels/sort_adjacent.phorm.
// Line-for-line: insertion sort over many small blocks, and an iterative
// heapsort whose sift-down is a private helper, as `_qsort` is in sort.cpp.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

void insertion_sort(int* a, int n, int blk) {
    int base = 0;
    while (base < n) {
        int i = base + 1;
        while (i < base + blk) {
            int key = a[i];
            int j = i - 1;
            NOVEC
            while (j >= base && a[j] > key) {
                a[j + 1] = a[j];
                --j;
            }
            a[j + 1] = key;
            ++i;
        }
        base += blk;
    }
}

static void _sift_down(int* a, int root, int n) {
    int r = root;
    while (true) {
        int child = r * 2 + 1;
        if (child >= n) { return; }
        if (child + 1 < n && a[child + 1] > a[child]) { ++child; }
        if (a[r] >= a[child]) { return; }
        int tmp = a[r];
        a[r] = a[child];
        a[child] = tmp;
        r = child;
    }
}

void heapsort_iter(int* a, int n) {
    int start = n / 2 - 1;
    while (start >= 0) {
        _sift_down(a, start, n);
        --start;
    }
    int end = n - 1;
    while (end > 0) {
        int tmp = a[0];
        a[0] = a[end];
        a[end] = tmp;
        _sift_down(a, 0, end);
        --end;
    }
}

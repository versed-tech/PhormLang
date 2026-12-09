// Sort kernel -- C/C++ equivalent of bench/kernels/sort.phorm.
// Line-for-line Lomuto-partition quicksort over int[].
// Header-free: only plain int + pointer.

static void _qsort(int* a, int lo, int hi) {
    if (lo >= hi) { return; }
    int pivot = a[hi];
    int i = lo - 1;
    for (int j = lo; j < hi; ++j) {
        if (a[j] <= pivot) {
            ++i;
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
    }
    int t = a[i + 1]; a[i + 1] = a[hi]; a[hi] = t;
    _qsort(a, lo, i);
    _qsort(a, i + 2, hi);
}

void qsort_int(int* a, int n) {
    _qsort(a, 0, n - 1);
}

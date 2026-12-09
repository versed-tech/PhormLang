// Memory-shape kernels -- C/C++ equivalent of bench/kernels/mem_shapes.phorm.
// Line-for-line: a serial dependence chain (list_sum), an overlapping window
// (stencil_1d), and the AoS/SoA pair that computes one number two ways.
//
// READING THE NUMBERS: aos_dot and soa_dot are only meaningful against each
// other. They do the same arithmetic over the same values and print the same
// checksum, so any difference between the two rows is addressing and nothing
// else. list_sum is the corpus' negative control -- the next address depends on
// the current load, so a pass that claims a win there is reporting noise.
//
// `Node` carries a pad field so its size is a power of two on both sides; the
// Phorm struct has the same three fields for the same reason.
#ifdef PHORM_NOVEC
#  define NOVEC __pragma(loop(no_vector))
#else
#  define NOVEC
#endif

struct Node { Node* next; int val; int pad; };
struct Vec3 { int x; int y; int z; };

long long list_sum(Node* head, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = t;
        for (Node* p = head; p != nullptr; p = p->next)
            s += p->val;
        acc += s;
    }
    return acc;
}

long long stencil_1d(int* dst, int* src, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        NOVEC
        for (int i = 1; i < n - 1; ++i)
            dst[i] = src[i - 1] + src[i] + src[i + 1];
        acc += dst[n - 2];
    }
    return acc;
}

long long aos_dot(Vec3* p, Vec3* q, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = t;
        NOVEC
        for (int i = 0; i < n; ++i)
            s += p[i].x * q[i].x + p[i].y * q[i].y + p[i].z * q[i].z;
        acc += s;
    }
    return acc;
}

long long soa_dot(int* px, int* py, int* pz,
                  int* qx, int* qy, int* qz, int n, int iters) {
    long long acc = 0;
    for (int t = 0; t < iters; ++t) {
        int s = t;
        NOVEC
        for (int i = 0; i < n; ++i)
            s += px[i] * qx[i] + py[i] * qy[i] + pz[i] * qz[i];
        acc += s;
    }
    return acc;
}

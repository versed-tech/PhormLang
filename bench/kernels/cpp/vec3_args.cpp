// vec3_args kernel -- C/C++ equivalent of bench/kernels/vec3_args.phorm: the same
// 3-vector struct passed by value, the same operation order, NOINLINE where the Phorm
// file says #noinline. The rotation is a struct of nine doubles passed by const value,
// C++'s spelling of Phorm's `const double<9>` parameter (a fixed array by value).
// Header-free: Phorm i64 maps to long long on x86-64.
#include <cmath>

#if defined(_MSC_VER) && !defined(__clang__)
#  define NOINLINE __declspec(noinline)
#else
#  define NOINLINE __attribute__((noinline))
#endif

struct V3 { double x; double y; double z; };
struct M9 { double m[9]; };
struct Obj { M9 mat; V3 pos; double size[3]; };

static V3 v3(double x, double y, double z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
static V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static double vdot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 vcross(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

NOINLINE double det3_n(const V3 a, const V3 b, const V3 c) { return vdot(a, vcross(b, c)); }
NOINLINE double fwd_n(const V3 a, const V3 b, const V3 c) { return det3_n(a, b, c) - det3_n(c, b, a); }
static double det3_i(const V3 a, const V3 b, const V3 c) { return vdot(a, vcross(b, c)); }
static double fwd_i(const V3 a, const V3 b, const V3 c) { return det3_i(a, b, c) - det3_i(c, b, a); }

long long vec3_forward(const V3* p, int n, int iters) {
    double acc = 0.0;
    for (int r = 0; r < iters; ++r)
        for (int i = 0; i < n - 2; ++i) acc += fwd_n(p[i], p[i + 1], p[i + 2]);
    return (long long)(acc * 1024.0);
}

long long vec3_inline(const V3* p, int n, int iters) {
    double acc = 0.0;
    for (int r = 0; r < iters; ++r)
        for (int i = 0; i < n - 2; ++i) acc += fwd_i(p[i], p[i + 1], p[i + 2]);
    return (long long)(acc * 1024.0);
}

static V3 mat_tvec(const M9 m, const V3 d) {
    return v3(m.m[0] * d.x + m.m[3] * d.y + m.m[6] * d.z,
              m.m[1] * d.x + m.m[4] * d.y + m.m[7] * d.z,
              m.m[2] * d.x + m.m[5] * d.y + m.m[8] * d.z);
}
static V3 global_coord(const M9 m, const V3 pos, const double l1, const double l2, const double l3) {
    return v3(m.m[0] * l1 + m.m[1] * l2 + m.m[2] * l3 + pos.x,
              m.m[3] * l1 + m.m[4] * l2 + m.m[5] * l3 + pos.y,
              m.m[6] * l1 + m.m[7] * l2 + m.m[8] * l3 + pos.z);
}
NOINLINE V3 ellipsoid_support(const Obj* o, const V3 dir) {
    const V3 ld = mat_tvec(o->mat, dir);
    const double sx = ld.x * o->size[0];
    const double sy = ld.y * o->size[1];
    const double sz = ld.z * o->size[2];
    const double norm2 = sx * sx + sy * sy + sz * sz;
    if (norm2 < 1e-30) {
        return o->pos + v3(o->mat.m[0] * o->size[0], o->mat.m[3] * o->size[0], o->mat.m[6] * o->size[0]);
    }
    const double inv = 1.0 / std::sqrt(norm2);
    return global_coord(o->mat, o->pos, sx * inv * o->size[0], sy * inv * o->size[1], sz * inv * o->size[2]);
}

long long vec3_support(const Obj* objs, const V3* dirs, int n, int iters) {
    double acc = 0.0;
    for (int r = 0; r < iters; ++r)
        for (int i = 0; i < n; ++i) {
            const V3 s = ellipsoid_support(&objs[i], dirs[i]);
            acc += s.x + s.y + s.z;
        }
    return (long long)(acc * 1024.0);
}

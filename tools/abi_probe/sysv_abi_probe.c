// C side of the SysV aggregate ABI probe. Compiled to a shared library and
// called from sysv_abi_probe.phorm beside it, so the C compiler's own
// classification is the oracle: whatever gcc/clang does here is what Phorm has
// to match.
//
// The point is the MEMORY class (aggregates over 16 bytes, passed by value on
// the stack), which nothing else in the tree exercises -- Phorm-to-Phorm calls
// pass aggregates by pointer because a Phorm aggregate parameter is a borrow.
#include <stdint.h>

typedef struct { int64_t a, b, c; } Large24;              // MEMORY: 3 slots
typedef struct { int64_t a, b, c, d, e, f; } Large48;      // MEMORY: 6 slots (raylib Font's shape)
typedef struct { double x, y; } Vec2d;                     // SSE:SSE register pair
typedef struct { int64_t p; int32_t n; } Mixed12;          // INTEGER, one and a half eightbytes

int64_t probe_large24(Large24 v) {
    return v.a * 100 + v.b * 10 + v.c;
}

// A MEMORY aggregate with register args on BOTH sides of it: the ones after it
// must still land in the right registers, and the stack ordinal of a later
// stack argument must start past the whole object rather than 8 bytes in.
int64_t probe_mixed(int64_t p1, Large24 v, int64_t p2, Vec2d d, Mixed12 m) {
    return p1 * 1000 + v.a * 100 + p2 * 10 + (int64_t)(d.x + d.y) + m.p + m.n;
}

// Six integer args fill RDI..R9, so the aggregate AND the trailing scalar are
// both stack-passed and their ordinals have to account for its size.
int64_t probe_spilled(int64_t a1, int64_t a2, int64_t a3, int64_t a4,
                      int64_t a5, int64_t a6, Large48 big, int64_t tail) {
    return a1 + a6 + big.a + big.f + tail;
}

// A register-pair aggregate after six integer args: RDI..R9 are taken, so it cannot have both
// its registers and goes ON THE STACK WHOLE (psABI all-or-nothing) -- its SSE half does not take
// XMM0, which stays for the trailing double.
typedef struct { int64_t n; double d; } IntSse16;         // INTEGER, SSE

double probe_pair_exhausted(int64_t a1, int64_t a2, int64_t a3, int64_t a4,
                            int64_t a5, int64_t a6, IntSse16 m, double x) {
    return (double)(a1 + a6 + m.n) + m.d * 10.0 + x;
}

// ---- RETURNS -------------------------------------------------------------
//
// The other direction. Over 16 bytes SysV returns through a hidden pointer the
// caller supplies in RDI -- which consumes the first INTEGER register, so every
// declared argument shifts one along -- and the callee hands that same pointer
// back in RAX. At or under 16 bytes the value comes back in registers, split by
// the same eightbyte classification as arguments.

Large24 ret_large24(int64_t a, int64_t b, int64_t c) {
    Large24 v; v.a = a; v.b = b; v.c = c;
    return v;
}

// Hidden return pointer AND six declared integer arguments: with RDI taken by
// the sret pointer only five of them can be register-passed, so the sixth goes
// on the stack. Gets the shift wrong and a6 reads as garbage.
Large48 ret_large48(int64_t a1, int64_t a2, int64_t a3,
                    int64_t a4, int64_t a5, int64_t a6) {
    Large48 v;
    v.a = a1; v.b = a2; v.c = a3; v.d = a4; v.e = a5; v.f = a6;
    return v;
}

// 16 bytes, both eightbytes SSE -> XMM0:XMM1.
Vec2d ret_vec2d(double x, double y) {
    Vec2d v; v.x = x; v.y = y;
    return v;
}

// 12 bytes, one INTEGER eightbyte plus a partial one -> RAX:RDX, with the
// trailing eightbyte only half occupied.
Mixed12 ret_mixed12(int64_t p, int32_t n) {
    Mixed12 m; m.p = p; m.n = n;
    return m;
}

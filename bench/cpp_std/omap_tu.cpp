// omap_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for omap. The
// exerciser body lives in `exercise_omap.hpp`; this file contributes only the RUNGS and the
// calls that instantiate over them.
//
// THE RUNGS ARE KEY/VALUE PAIRS, as umap's are, but the axis is exercised differently: three
// value shapes against an int key (scalar, trivial aggregate, owning) plus one MANAGED
// ORDERED key, which forces the retire/destroy paths on the KEY array specifically -- where
// umap's fourth rung varied the key's hash overload instead.
//
// Includes exercise_omap.hpp (hence omap.hpp, array.hpp, memory.hpp) and NOTHING ELSE,
// matching omap_tu.phorm's `import omap;`.
//
// Kept in lockstep with omap_tu.phorm: same rungs, same order.
#include "exercise_omap.hpp"

namespace {

struct Point {          // trivial aggregate: memcpy path, no cleanup
    int x;
    int y;
};

struct Owning {         // needs_cleanup: owns heap through its Array field
    pstd::Array<int> tags;
};

struct OKey {           // MANAGED ORDERED key
    int a;
    pstd::Array<int> tags;
    bool operator==(const OKey& o) const { return a == o.a; }
    bool operator<(const OKey& o) const { return a < o.a; }
};

}  // namespace

int main() {
    // ONE loop filling both arrays, matching omap_tu.phorm. A `counted<T>(n)` factory
    // template stood here and read better as C++, but it made this TU instantiate an extra
    // template the Phorm side never compiles, which is exactly the kind of difference a
    // COMPILE-axis TU must not carry. The fidelity rule ports the Phorm source shape.
    pstd::Array<int> ki;
    pstd::Array<OKey> ko;
    for (size_t i = 0; i <= pbench::OMAP_N; ++i) {
        pstd::push(ki, static_cast<int>(i));
        OKey k;
        k.a = static_cast<int>(i);
        pstd::push(k.tags, static_cast<int>(i));
        pstd::push(ko, k);
    }
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);

    size_t acc = 0;
    acc += pbench::exercise_omap<int, int>(ki, 7, 11);                       // scalar value
    acc += pbench::exercise_omap<int, Point>(ki, Point{1, 2}, Point{3, 4});  // aggregate
    acc += pbench::exercise_omap<int, Owning>(ki, o1, o2);                   // OWNING value
    acc += pbench::exercise_omap<OKey, int>(ko, 7, 11);                      // MANAGED key
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form".
    // `exercise_omap` returns 686 for every K and V, so four rungs give 2744.
    return static_cast<int>(acc) - 2744;
}

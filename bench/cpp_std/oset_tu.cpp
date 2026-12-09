// oset_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for oset. The
// exerciser body lives in `exercise_oset.hpp`; this file contributes only the RUNGS and the
// calls that instantiate over them.
//
// THE RUNGS ARE ELEMENT TYPES: two integer widths plus a MANAGED ordered struct, which is the
// shape that forces the retire/destroy paths the B-tree's split, borrow and merge all depend
// on. An ordered container needs `<` and `==` rather than a `hash`, so the element-type
// contract differs from uset's even though the rung axis is the same.
//
// Includes exercise_oset.hpp (hence oset.hpp, array.hpp, memory.hpp) and NOTHING ELSE,
// matching oset_tu.phorm's `import oset;`.
//
// Kept in lockstep with oset_tu.phorm: same rungs, same order.
#include "exercise_oset.hpp"

// Explicit, not transitive. The hash containers reach <cstdint> through hash.hpp; oset has no
// such edge, and clang happened to supply uint64_t anyway while g++ correctly did not.
#include <cstdint>

namespace {

struct OKey {           // needs_cleanup: owns heap through its Array field
    int a;
    pstd::Array<int> tags;
    bool operator==(const OKey& o) const { return a == o.a; }
    bool operator<(const OKey& o) const { return a < o.a; }
};

}  // namespace

int main() {
    // ONE loop filling all three arrays, matching oset_tu.phorm. A `counted<T>(n)` factory
    // template stood here and read better as C++, but it made this TU instantiate two extra
    // templates the Phorm side never compiles, which is exactly the kind of difference a
    // COMPILE-axis TU must not carry. The fidelity rule ports the Phorm source shape.
    pstd::Array<int> ai;
    pstd::Array<uint64_t> au;
    pstd::Array<OKey> ak;
    for (size_t i = 0; i <= pbench::OSET_N; ++i) {
        pstd::push(ai, static_cast<int>(i));
        pstd::push(au, static_cast<uint64_t>(i));
        OKey k;
        k.a = static_cast<int>(i);
        pstd::push(k.tags, static_cast<int>(i));
        pstd::push(ak, k);
    }

    size_t acc = 0;
    acc += pbench::exercise_oset<int>(ai);        // int element
    acc += pbench::exercise_oset<uint64_t>(au);   // u64 element
    acc += pbench::exercise_oset<OKey>(ak);       // MANAGED ordered element
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form".
    // `exercise_oset` returns 484 for every element type, so three rungs give 1452.
    return static_cast<int>(acc) - 1452;
}

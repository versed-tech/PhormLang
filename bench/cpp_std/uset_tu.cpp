// uset_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for uset. The
// exerciser body lives in `exercise_uset.hpp`; this file contributes only the RUNGS and the
// calls that instantiate over them.
//
// THE RUNGS ARE ELEMENT TYPES, back to the axis array/deque/small_array use -- a set has one
// type parameter where umap has two. Two integer widths, which select different `hash`
// overloads, plus a MANAGED user-hashable struct, which forces the relocate and destroy paths
// and is the shape on the vacated-slot path.
//
// Includes exercise_uset.hpp (hence uset.hpp, umap.hpp, array.hpp, hash.hpp, memory.hpp) and
// NOTHING ELSE, matching uset_tu.phorm's `import uset;`.
//
// Kept in lockstep with uset_tu.phorm: same rungs, same order.
#include "exercise_uset.hpp"

namespace {

struct HKey {           // needs_cleanup: owns heap through its Array field
    int a;
    pstd::Array<int> tags;
    bool operator==(const HKey& o) const { return a == o.a; }
};

// DIVERGENCE 14 (README.md): the user-defined hash must live in HKey's OWN namespace, where
// ADL will find it at instantiation. Phorm derives HASHABLE from registering a `hash` taking
// exactly the type and does not care where it sits; C++ parses uset.hpp's templates before
// this type exists, so a hash declared in `pstd` after the include is invisible to them
// ("neither visible in the template definition nor found by argument-dependent lookup").
size_t hash(const HKey& k) { return pstd::hash_mix(static_cast<uint64_t>(k.a)); }

}  // namespace

int main() {
    // ONE loop filling all three arrays, matching uset_tu.phorm. A `counted<T>(n)` factory
    // template stood here and read better as C++, but it made this TU instantiate two extra
    // templates the Phorm side never compiles, which is exactly the kind of difference a
    // COMPILE-axis TU must not carry. The fidelity rule ports the Phorm source shape.
    pstd::Array<int> ai;
    pstd::Array<uint64_t> au;
    pstd::Array<HKey> ak;
    for (size_t i = 0; i <= pbench::USET_N; ++i) {
        pstd::push(ai, static_cast<int>(i));
        pstd::push(au, static_cast<uint64_t>(i));
        HKey k;
        k.a = static_cast<int>(i);
        pstd::push(k.tags, static_cast<int>(i));
        pstd::push(ak, k);
    }

    size_t acc = 0;
    acc += pbench::exercise_uset<int>(ai);        // int element
    acc += pbench::exercise_uset<uint64_t>(au);   // u64 element: a different hash overload
    acc += pbench::exercise_uset<HKey>(ak);       // MANAGED, user-hashable element
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form".
    // `exercise_uset` returns 293 for every element type, so three rungs give 879.
    return static_cast<int>(acc) - 879;
}

// umap_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for umap. The
// exerciser body lives in `exercise_umap.hpp`; this file contributes only the RUNGS and the
// calls that instantiate over them.
//
// THE RUNGS ARE KEY/VALUE PAIRS, which is what this container adds to the corpus. The other
// four TUs vary one element type (or, for bitset, N); a map has two independent type
// parameters, so the axis is their COMBINATION. Three value shapes against a fixed key type
// (scalar, trivial aggregate, owning) plus one different KEY type, which independently
// selects a `hash` overload and changes the bucket layout.
//
// Includes exercise_umap.hpp (hence umap.hpp, array.hpp, hash.hpp, memory.hpp, pair.hpp) and
// NOTHING ELSE, matching umap_tu.phorm's `import umap;`.
//
// Kept in lockstep with umap_tu.phorm: same rungs, same order.
#include "exercise_umap.hpp"

namespace {

struct Point {           // trivial aggregate: memcpy path, no cleanup
    int x;
    int y;
};

struct Owning {          // needs_cleanup: per-entry relocation plus destructor recursion
    pstd::Array<int> tags;
};

}  // namespace

int main() {
    size_t acc = 0;
    acc += pbench::exercise_umap<int, int>(0, 7, 11);                        // scalar value
    acc += pbench::exercise_umap<int, Point>(0, Point{1, 2}, Point{3, 4});   // aggregate
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);
    acc += pbench::exercise_umap<int, Owning>(0, o1, o2);                    // OWNING value
    acc += pbench::exercise_umap<uint64_t, int>(0, 7, 11);                   // u64 key
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form".
    // `exercise_umap` returns 396 for every K and V, so four rungs give 1584.
    return static_cast<int>(acc) - 1584;
}

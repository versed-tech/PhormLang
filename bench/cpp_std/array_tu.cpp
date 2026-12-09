// array_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured.
//
// The exerciser body lives in `exercise.hpp`, shared with the baseline TU and with every
// generated rung of the element-type ladder. This file contributes only the ELEMENT TYPES
// and the calls that instantiate over them.
//
// The element types mirror what real Phorm code puts in an Array: a trivially-copyable
// scalar (memcpy path, no destructor), a trivial aggregate, and an OWNING type that forces
// the per-element assign path plus real destructor work. The third is the one an int-only
// generated corpus can never produce and the reason this corpus exists.
//
// Includes exercise.hpp (hence array.hpp) and NOTHING ELSE, matching array_tu.phorm's
// `import array;`. Pulling <string> in for Owning would be the C++ equivalent of
// `import std;`: it charges this TU for a library the corpus is not measuring. An owning
// Array<int> field gives the same destructor recursion and per-element assign path.
//
// Kept in lockstep with array_tu.phorm: same element types, same order.
#include "exercise.hpp"

namespace {

struct Point {           // trivial aggregate: memcpy path, no cleanup
    int x;
    int y;
    bool operator==(const Point& o) const { return x == o.x && y == o.y; }
};

struct Owning {          // needs_cleanup: per-element assign + destructor recursion
    pstd::Array<int> tags;
    bool operator==(const Owning& o) const { return pstd::len(tags) == pstd::len(o.tags); }
};

}  // namespace

int main() {
    size_t acc = 0;
    acc += pbench::exercise<int>(7, 11);
    acc += pbench::exercise<Point>(Point{1, 2}, Point{3, 4});
    // Distinct lengths so find/contains/== take both branches under operator==.
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);
    acc += pbench::exercise<Owning>(o1, o2);
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and
    // anything else means "did not". `exercise<T>` returns 298 for every element type (the
    // derivation is in README.md), so three types give 894.
    //
    // A DIFFERENCE HAS NO DEGREE OF FREEDOM; A REDUCTION HAS ONE. When each half picks its
    // own way to squeeze the accumulator into an exit code, the two can disagree while the
    // accumulators agree perfectly: masking 894 with `& 0x7f` gives 126 where `% 127` gives
    // 5. A checksum whose halves disagree by construction can never catch a port that
    // disagrees for a real reason, and it has to be read against a magic number kept in a
    // second place. `acc - expected` is the same expression in both languages and is right
    // for only one value.
    return static_cast<int>(acc) - 894;
}

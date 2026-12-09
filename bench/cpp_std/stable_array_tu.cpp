// stable_array_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for
// stable_array<T, PREALLOC>. The exerciser body lives in `exercise_stable_array.hpp`; this
// file contributes only the ELEMENT TYPES and the calls that instantiate over them.
//
// SAME THREE ELEMENT TYPES AS array_tu.cpp, deque_tu.cpp and small_array_tu.cpp,
// deliberately: holding the type axis fixed is what lets the containers' rungs be compared to
// each other rather than only to their own baseline. That is also why `operator==` is defined
// for both structs here even though nothing in this exerciser calls it -- the element type
// DEFINITIONS are what is being held fixed, so they stay identical across the TUs.
//
// PREALLOC = 4 for every type, matching small_array's N so the two inline-storage containers
// cross their boundary at the same element count. PREALLOC is part of the TYPE, so a second
// value would be a second instantiation of every function -- a real axis, but a different one
// from the element-type ladder.
//
// PREALLOC IS >= 1 ON BOTH SIDES: `T inline_seg[0]` is ill-formed in C++, while Phorm allows
// `stable_array<T, 0>`. See stable_array.hpp for the full list of the three forced
// divergences.
//
// Includes exercise_stable_array.hpp (hence stable_array.hpp, bits.hpp, memory.hpp) plus
// array.hpp, and NOTHING ELSE, matching stable_array_tu.phorm's `import stable_array;` and
// `import array;`.
//
// ARRAY IS THE ELEMENT TYPE'S DEPENDENCY, NOT THE CONTAINER'S, and that is worth one line
// because it is a real difference from small_array. small_array.hpp includes array.hpp because
// its spilled arm IS an Array; stable_array owns raw shelves and never mentions Array, so the
// include is here, where `Owning` needs it, rather than being pulled in behind the container.
// Both TUs pay for it either way; only this file says why.
//
// Kept in lockstep with stable_array_tu.phorm: same element types, same order, same PREALLOC.
#include "array.hpp"
#include "exercise_stable_array.hpp"

namespace {

struct Point {           // trivial aggregate: memcpy path, no cleanup
    int x;
    int y;
    bool operator==(const Point& o) const { return x == o.x && y == o.y; }
};

struct Owning {          // needs_cleanup: per-element assign + real destructor work
    pstd::Array<int> tags;
    bool operator==(const Owning& o) const { return pstd::len(tags) == pstd::len(o.tags); }
};

}  // namespace

int main() {
    size_t acc = 0;
    acc += pbench::exercise_stable_array<int, 4>(7, 11);
    acc += pbench::exercise_stable_array<Point, 4>(Point{1, 2}, Point{3, 4});
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);
    acc += pbench::exercise_stable_array<Owning, 4>(o1, o2);
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and anything
    // else means "did not". `exercise_stable_array<T, P>` returns `8P + 5`, so three types at
    // P = 4 give 3 * (8 * 4 + 5) = 111. See array_tu.cpp for why a difference and not a
    // reduction.
    return static_cast<int>(acc) - 111;
}

// ring_array_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for
// ring_array<T>. The exerciser body lives in `exercise_ring_array.hpp`; this file contributes
// only the ELEMENT TYPES and the calls that instantiate over them.
//
// SAME THREE ELEMENT TYPES AS array_tu.cpp, deque_tu.cpp and small_array_tu.cpp,
// deliberately: holding the type axis fixed is what lets the containers' rungs be compared to
// each other rather than only to their own baseline. `operator==` is defined for both structs
// even though nothing in this exerciser calls it -- the element type DEFINITIONS are what is
// held fixed, so they stay identical across the TUs.
//
// ONE TYPE PARAMETER, so unlike small_array and stable_array there is no second value to fix.
//
// Includes exercise_ring_array.hpp (hence ring_array.hpp, array.hpp, memory.hpp, span.hpp) and
// NOTHING ELSE, matching ring_array_tu.phorm's `import ring_array;`. array.hpp arrives through
// the container here, unlike the stable_array TU, because a ring IS backed by an Array.
//
// Kept in lockstep with ring_array_tu.phorm: same element types, same order.
#include "exercise_ring_array.hpp"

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
    acc += pbench::exercise_ring_array<int>(7, 11);
    acc += pbench::exercise_ring_array<Point>(Point{1, 2}, Point{3, 4});
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);
    acc += pbench::exercise_ring_array<Owning>(o1, o2);
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and anything
    // else means "did not". `exercise_ring_array<T>` returns 179 for every element type, so
    // three rungs give 537. See array_tu.cpp for why a difference and not a reduction.
    return static_cast<int>(acc) - 537;
}

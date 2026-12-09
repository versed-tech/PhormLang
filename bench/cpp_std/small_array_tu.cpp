// small_array_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for
// small_array<T, N>. The exerciser body lives in `exercise_small_array.hpp`; this file
// contributes only the ELEMENT TYPES and the calls that instantiate over them.
//
// SAME THREE ELEMENT TYPES AS array_tu.cpp and deque_tu.cpp, deliberately: holding the type
// axis fixed is what lets the three containers' rungs be compared to each other rather than
// only to their own baseline.
//
// N = 4 for every type, so the inline buffer is small enough that N + 1 pushes reach the
// spill without a long loop. N is part of the TYPE here, so a second N would be a second
// specialization of every function -- a real axis, but a different one from the element-type
// ladder, and mixing them would make neither readable.
//
// Includes exercise_small_array.hpp (hence small_array.hpp, memory.hpp, array.hpp) and
// NOTHING ELSE, matching small_array_tu.phorm's `import small_array;`.
//
// Kept in lockstep with small_array_tu.phorm: same element types, same order, same N.
#include "exercise_small_array.hpp"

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
    acc += pbench::exercise_small_array<int, 4>(7, 11);
    acc += pbench::exercise_small_array<Point, 4>(Point{1, 2}, Point{3, 4});
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);
    acc += pbench::exercise_small_array<Owning, 4>(o1, o2);
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and
    // anything else means "did not". `exercise_small_array<T, N>` returns `7N + 10`, so three
    // types at N=4 give 3 * (7 * 4 + 10) = 114. See array_tu.cpp for why a difference and not
    // a reduction.
    return static_cast<int>(acc) - 114;
}

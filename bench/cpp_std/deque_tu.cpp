// deque_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured, for deque<T>.
//
// The exerciser body lives in `exercise_deque.hpp`. This file contributes only the ELEMENT
// TYPES and the calls that instantiate over them.
//
// SAME THREE ELEMENT TYPES AS array_tu.cpp, deliberately: a trivially-copyable scalar, a
// trivial aggregate, and an OWNING type that forces real destructor work. Keeping the type
// axis identical is what lets the two containers' rungs be compared to each other rather
// than only to their own baseline -- the point of porting a SECOND container is to vary the
// container shape while holding everything else fixed.
//
// A pinned (noncopyable) element would be the one type deque admits and Array refuses, and
// it is deliberately NOT here: the by-value push wrappers take T by value, so a noncopyable
// T cannot reach them, and dropping those calls would change the API surface between the two
// containers' exercisers. The pinned case belongs in a correctness test, not in a corpus
// whose whole job is to hold the work comparable.
//
// Includes exercise_deque.hpp (hence deque.hpp, hence array.hpp) and NOTHING ELSE, matching
// deque_tu.phorm's `import deque;`.
//
// Kept in lockstep with deque_tu.phorm: same element types, same order.
#include "exercise_deque.hpp"

namespace {

struct Point {           // trivial aggregate: memcpy path, no cleanup
    int x;
    int y;
    bool operator==(const Point& o) const { return x == o.x && y == o.y; }
};

struct Owning {          // needs_cleanup: real destructor recursion through the blocks
    pstd::Array<int> tags;
    bool operator==(const Owning& o) const { return pstd::len(tags) == pstd::len(o.tags); }
};

}  // namespace

int main() {
    size_t acc = 0;
    acc += pbench::exercise_deque<int>(7, 11);
    acc += pbench::exercise_deque<Point>(Point{1, 2}, Point{3, 4});
    Owning o1;
    pstd::push(o1.tags, 1);
    Owning o2;
    pstd::push(o2.tags, 1);
    pstd::push(o2.tags, 2);
    acc += pbench::exercise_deque<Owning>(o1, o2);
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and
    // anything else means "did not". Each element type returns
    // `8 * _deque_block_cap<T>() + 49` (derived in README.md), which is 8241 for `int`
    // (B=1024) and 4145 each for `Point` and `Owning` (both 8 bytes, B=512), totalling
    // 16531. See array_tu.cpp for why a difference and not a reduction.
    return static_cast<int>(acc) - 16531;
}

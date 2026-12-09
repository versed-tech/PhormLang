// priority_queue_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for
// priority_queue<T>. The exerciser body lives in `exercise_priority_queue.hpp`; this file
// contributes only the ELEMENT TYPES and the calls that instantiate over them.
//
// SAME THREE ELEMENT TYPES AS oset_tu.cpp, not array_tu's: this container ORDERS its elements,
// so the type axis has to be ordered types. `int`, `uint64_t`, and a managed struct that owns
// heap through a field.
//
// Includes exercise_priority_queue.hpp (hence priority_queue.hpp, heap.hpp, closure.hpp,
// array.hpp) and NOTHING ELSE, matching priority_queue_tu.phorm's `import priority_queue;`.
// See README.md for the one place that correspondence is IMPERFECT for this module: heap.hpp
// reproduces only the heap section of a 735-line `algorithm` module.
//
// Kept in lockstep with priority_queue_tu.phorm: same element types, same order.
#include "exercise_priority_queue.hpp"

#include <cstdint>

namespace {

struct PKey {            // needs_cleanup: owns heap through a field, and is ORDERED
    int a;
    pstd::Array<int> tags;
    bool operator==(const PKey& o) const { return a == o.a; }
    bool operator<(const PKey& o) const { return a < o.a; }
    bool operator>(const PKey& o) const { return a > o.a; }
};

}  // namespace

int main() {
    pstd::Array<int> ai;
    pstd::Array<uint64_t> au;
    pstd::Array<PKey> ak;
    for (size_t i = 0; i < pbench::PQ_N; ++i) {
        pstd::push(ai, static_cast<int>(i));
        pstd::push(au, static_cast<uint64_t>(i));
        PKey k;
        k.a = static_cast<int>(i);
        pstd::push(k.tags, static_cast<int>(i));
        pstd::push(ak, k);
    }

    size_t acc = 0;
    acc += pbench::exercise_priority_queue(ai);      // int element
    acc += pbench::exercise_priority_queue(au);      // uint64_t element
    acc += pbench::exercise_priority_queue(ak);      // MANAGED ordered element
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and anything
    // else means "did not". `exercise_priority_queue` returns 327 for every element type, so
    // three rungs give 981. See array_tu.cpp for why a difference and not a reduction.
    return static_cast<int>(acc) - 981;
}

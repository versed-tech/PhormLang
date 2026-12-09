// exercise_span.hpp -- the ONE C++ span exerciser body, the twin of exercise_span.phorm.
//
// TAKES THE BACKING ARRAY BY REFERENCE, because a span is a VIEW: constructing one from a
// temporary is precisely the dangle the type's design warns about, and the C++ port makes
// that a compile error (`span(Array<T>&&) = delete`). Passing the array in also keeps the
// storage's lifetime obviously longer than every view taken of it here.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term is a length or a flag --
// a span has no capacity, no growth policy and no cleanup, so there is nothing else it could
// accumulate. With 64 elements the body must return
//
//     exercise_span(a) == 338
//
// for EVERY element type, derived in README.md.
//
// Kept in lockstep with exercise_span.phorm: same operations, same order.

#pragma once

#include "span.hpp"

#include <cstddef>

namespace pbench {

inline constexpr size_t SPAN_N = 64;
// The fixed-size buffer rung, which exercises the `T (*)[N]` constructor -- the one shape a
// span can view that no owning container produces.
inline constexpr size_t SPAN_BUF = 16;

template <class T>
size_t exercise_span(pstd::Array<T>& a) {
    size_t acc = 0;

    pstd::span<T> sp(a);                                   // from an owning Array
    acc += pstd::len(sp);                                  // 64
    if (!pstd::empty(sp)) { acc += 1; }                    // +1

    // Read every element through `at` (the const-receiver reader) ...
    size_t seen = 0;
    for (size_t i = 0; i < pstd::len(sp); ++i) { (void)pstd::at(sp, i); seen += 1; }
    acc += seen;                                           // +64

    // ... and again through operator[], which yields an LVALUE and is the write path.
    size_t seen2 = 0;
    for (size_t i = 0; i < pstd::len(sp); ++i) { (void)*sp[i]; seen2 += 1; }
    acc += seen2;                                          // +64

    (void)pstd::front(sp);
    (void)pstd::back(sp);
    if (pstd::data(sp) != nullptr) { acc += 1; }           // +1

    // Slicing: a plain tail, a bounded window, a length CLAMPED to what remains, and an
    // out-of-range start that must yield an empty view rather than an error.
    pstd::span<T> s1 = pstd::subspan(sp, 32);
    acc += pstd::len(s1);                                  // +32
    pstd::span<T> s2 = pstd::subspan(sp, 8, 16);
    acc += pstd::len(s2);                                  // +16
    pstd::span<T> s3 = pstd::subspan(sp, 60, 100);         // clamped to 4
    acc += pstd::len(s3);                                  // +4
    pstd::span<T> s4 = pstd::subspan(sp, 100);             // past the end
    acc += pstd::len(s4);                                  // +0
    if (pstd::empty(s4)) { acc += 1; }                     // +1

    pstd::span<T> cp(sp);                                  // copy: same storage, no clone
    acc += pstd::len(cp);                                  // +64

    pstd::span<T> d;                                       // default: null and empty
    acc += pstd::len(d);                                   // +0
    if (pstd::empty(d)) { acc += 1; }                      // +1

    pstd::span<T> raw(pstd::data(sp), 10);                 // the raw-pointer escape hatch
    acc += pstd::len(raw);                                 // +10

    T buf[SPAN_BUF] = {};                                  // the fixed-size-buffer ctor
    pstd::span<T> b(&buf);
    acc += pstd::len(b);                                   // +16

    return acc;                                            // 338
}

}  // namespace pbench

// exercise_stable_array.hpp -- the ONE C++ stable_array exerciser body, instantiated per
// element type. Same contract as exercise.hpp and exercise_small_array.hpp.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term folded into `acc` is a
// length, a flag whose value follows from the operation before it, or PREALLOC itself -- never
// a heap capacity, and never anything address-derived. `inline_capacity` is safe to accumulate
// where a shelf capacity would not be: it is exactly PREALLOC, a template argument, while a
// shelf capacity is `stable_shelf0_cap<T>() << s` and therefore a function of sizeof(T). An
// oracle that varied per element type would be testing the slab arithmetic, not the container.
//
// With that rule the whole body must return
//
//     8 * P + 5
//
// per element type. Derivation, in order of the statements below:
//
//     len on empty                                    0
//     empty flag                                     +1
//     inline_capacity                                 +P
//     len after P pushes (inline segment exactly full) +P
//     len after P more   (first heap shelf reached)   +2P
//     len after push_empty                            +(2P + 1)
//     const reads, returning len                      +(2P + 1)
//     empty flag after clear                          +1
//     len after clear                                 +0
//     len after one refilling push                    +1
//                                                    = 8P + 5
//
// Two runs agreeing proves the two ports match each other; only the predicted value proves
// either is right.
//
// CROSSING INTO THE SHELVES IS THE POINT. The 2P pushes take it one element past the inline
// segment and into dynamic shelf 0, which is the transition this container exists for: before
// it, indexing is a pointer add into the struct; after it, every access decomposes the index
// into a shelf and a box with a divide, an ilog2 and two shifts.
//
// IT STOPS AT SHELF 0, deliberately. Shelf 1 begins at P + s0 elements, and s0 is 1024 for a
// 4-byte T, so reaching it would need a thousand-iteration loop in a translation unit whose
// COMPILE time is the measurement. The multi-shelf path is measured in run_stable_array_tu's
// traverse row, which walks 4096 elements and therefore spans three shelves.
//
// NO COPY ANYWHERE. stable_array's copy is deleted, matching a Phorm module that exports no
// copy constructor.
//
// Kept in lockstep with exercise_stable_array.phorm: same operations, same order.
#include "stable_array.hpp"

namespace pbench {

// The const readers, reached through a const receiver. There is no const `data`, `front` or
// `back` to reach: the module exports none of them.
template <class T, size_t P>
size_t stable_array_const_reads(const pstd::stable_array<T, P>* sa) {
    const T* a0 = pstd::at(sa, 0);
    const T* s0 = (*sa)[0];
    (void)a0;
    (void)s0;
    return pstd::len(sa);
}

template <class T, size_t P>
size_t exercise_stable_array(const T& a_val, const T& b_val) {
    size_t acc = 0;

    pstd::stable_array<T, P> sa;
    acc += pstd::len(&sa);                          // 0
    if (pstd::empty(&sa)) acc += 1;                 // +1
    acc += pstd::inline_capacity(&sa);              // +P

    // Fill the inline segment exactly: the Pth push still does not touch the heap.
    for (size_t i = 0; i < P; ++i) pstd::push(&sa, a_val);
    acc += pstd::len(&sa);                          // +P

    // P more: this crosses into dynamic shelf 0, which is allocated on the first of them.
    for (size_t i = 0; i < P; ++i) pstd::push(&sa, b_val);
    acc += pstd::len(&sa);                          // +2P

    // The in-place form, which is the primary API: zeroed storage for the caller to fill.
    T* slot = pstd::push_empty(&sa);
    *slot = a_val;
    acc += pstd::len(&sa);                          // +(2P + 1)

    // Reached for the calls, not for the value: nothing address-derived is accumulated.
    T* a1 = pstd::at(&sa, P);                       // the first element on a shelf
    T* s1 = sa[P];
    (void)a1;
    (void)s1;

    acc += stable_array_const_reads(&sa);           // +(2P + 1)

    pstd::clear(&sa);
    if (pstd::empty(&sa)) acc += 1;                 // +1
    acc += pstd::len(&sa);                          // +0

    // clear KEEPS the shelves, so this refills without allocating -- the property the
    // DestroyAll shape exists for.
    pstd::push(&sa, a_val);
    acc += pstd::len(&sa);                          // +1

    return acc;                                     // 8P + 5
}

}  // namespace pbench

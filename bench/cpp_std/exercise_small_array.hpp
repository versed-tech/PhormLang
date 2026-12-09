// exercise_small_array.hpp -- the ONE C++ small_array exerciser body, instantiated per
// element type. Same contract as exercise.hpp and exercise_deque.hpp.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term folded into `acc` is a
// length, or a flag whose value follows from the operation before it -- never a capacity
// after the spill, and never anything address-derived. Capacity is accumulated only while
// INLINE, where it is exactly N; once spilled it is Array<T>'s growth policy, and an oracle
// that depends on that is testing the wrong module. With that rule the whole body must return
//
//     7 * N + 10
//
// per element type, derived in README.md. Two runs agreeing proves the two ports match each
// other; only the predicted value proves either is right.
//
// THE SPILL IS THE POINT. N + 1 pushes cross it, which is what separates this container from
// the two already ported: after the spill every accessor is reading through the other arm of
// the union, and the destructor has to branch on the tag bit to know that.
//
// Kept in lockstep with exercise_small_array.phorm: same operations, same order.
#include "small_array.hpp"

namespace pbench {

// The const readers, reached through a const receiver.
template <class T, size_t N>
size_t small_array_const_reads(const pstd::small_array<T, N>* sa) {
    const T* d = pstd::data(sa);
    const T* f = pstd::front(sa);
    const T* b = pstd::back(sa);
    const T* a0 = pstd::at(sa, 0);
    const T* s0 = (*sa)[0];
    (void)d;
    (void)f;
    (void)b;
    (void)a0;
    (void)s0;
    return pstd::len(sa);
}

template <class T, size_t N>
size_t exercise_small_array(const T& a_val, const T& b_val) {
    size_t acc = 0;

    pstd::small_array<T, N> sa;
    acc += pstd::len(&sa);                          // 0
    if (pstd::empty(&sa)) acc += 1;                 // +1
    if (pstd::is_inline(&sa)) acc += 1;             // +1
    acc += pstd::capacity(&sa);                     // +N, inline

    // Fill the inline buffer exactly: the Nth push still does not spill.
    for (size_t i = 0; i < N; ++i) pstd::push(&sa, a_val);
    acc += pstd::len(&sa);                          // +N
    if (pstd::is_inline(&sa)) acc += 1;             // +1
    acc += pstd::capacity(&sa);                     // +N, still inline

    // One more: this is the spill.
    T* slot = pstd::push_empty(&sa);
    *slot = b_val;
    if (!pstd::is_inline(&sa)) acc += 1;            // +1
    acc += pstd::len(&sa);                          // +(N+1)

    // Reached for the calls, not for the value: nothing address-derived is accumulated.
    T* d = pstd::data(&sa);
    T* f = pstd::front(&sa);
    T* b = pstd::back(&sa);
    T* a1 = pstd::at(&sa, 1);
    T* s1 = sa[1];
    (void)d;
    (void)f;
    (void)b;
    (void)a1;
    (void)s1;

    acc += small_array_const_reads(&sa);            // +(N+1)

    pstd::pop(&sa);
    acc += pstd::len(&sa);                          // +N

    // Copy ctor from a SPILLED source holding N elements. N fits inline, so the copy does not
    // allocate -- which is the branch the copy ctor exists for.
    pstd::small_array<T, N> cp = sa;
    acc += pstd::len(&cp);                          // +N
    if (pstd::is_inline(&cp)) acc += 1;             // +1

    pstd::clear(&sa);
    if (pstd::empty(&sa)) acc += 1;                 // +1
    // clear KEEPS the spilled block, so this is still the heap arm.
    if (!pstd::is_inline(&sa)) acc += 1;            // +1
    acc += pstd::len(&sa);                          // +0

    pstd::reserve(&sa, 2 * N);                      // reserve on the spilled arm
    acc += pstd::len(&sa);                          // +0

    pstd::push(&sa, a_val);
    acc += pstd::len(&sa);                          // +1

    return acc;                                     // 7N + 10
}

}  // namespace pbench

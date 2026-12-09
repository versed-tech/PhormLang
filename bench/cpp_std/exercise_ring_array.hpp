// exercise_ring_array.hpp -- the ONE C++ ring_array exerciser body, instantiated per element
// type. Same contract as exercise.hpp and exercise_deque.hpp.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM, and it returns
//
//     179
//
// for every element type. Derivation, in order of the statements below:
//
//     empty flag                              +1
//     capacity after reserve(16)             +16
//     len after 8 push_back                   +8
//     len after 4 push_front                 +12
//     const reads, returning len             +12
//     len after pop_front                    +11
//     len after pop_back                     +10
//     len of the make_contiguous span        +10
//     capacity after make_contiguous         +16
//     len after 7 more push_back             +17
//     capacity after crossing 16             +32
//     empty flag after clear                  +1
//     len after clear                         +0
//     capacity after clear                   +32
//     len after one refilling push_back       +1
//                                           = 179
//
// CAPACITY IS ACCUMULATED HERE, WHERE exercise_small_array REFUSED TO. Not an inconsistency:
// the rule is "never a value that depends on a growth policy belonging to another module".
// small_array's post-spill capacity is Array<T>'s policy. ring_array's capacity is its OWN
// policy (0 -> 8 -> doubling) and is INDEPENDENT OF sizeof(T), because `capacity` reads
// `len(buf)`, which `_ring_array_relinearize` sets to exactly the requested power of two. An
// oracle that varied by element type would be measuring slab arithmetic; this one cannot.
//
// THE RING IS DELIBERATELY WRAPPED BEFORE EVERY INTERESTING OPERATION. 8 push_back then 4
// push_front leaves head at 12 with capacity 16, so the live elements occupy slots 12..15 and
// 0..7 -- two runs, not one. Everything after that point exercises the two-run path.
// push_front is also what drives head UNDERFLOW, the case the module writes as
// `(head + cap - 1) & (cap - 1)` because head is unsigned.
//
// Kept in lockstep with exercise_ring_array.phorm: same operations, same order.
#include "ring_array.hpp"
#include "span.hpp"

namespace pbench {

// The const readers, reached through a const receiver.
template <class T>
size_t ring_array_const_reads(const pstd::ring_array<T>* r) {
    const T* f = pstd::front(r);
    const T* b = pstd::back(r);
    const T* a0 = pstd::at(r, 0);
    const T* s0 = (*r)[0];
    (void)f;
    (void)b;
    (void)a0;
    (void)s0;
    return pstd::len(r);
}

template <class T>
size_t exercise_ring_array(const T& a_val, const T& b_val) {
    size_t acc = 0;

    pstd::ring_array<T> r;
    if (pstd::empty(&r)) acc += 1;                  // +1

    // 0 -> 8 -> 16 by the module's own doubling, so this is exactly 16.
    pstd::reserve(&r, 16);
    acc += pstd::capacity(&r);                      // +16

    for (size_t i = 0; i < 8; ++i) pstd::push_back(&r, a_val);
    acc += pstd::len(&r);                           // +8

    // Head UNDERFLOWS on each of these: 0 -> 15 -> 14 -> 13 -> 12. The ring is now wrapped.
    for (size_t i = 0; i < 4; ++i) pstd::push_front(&r, b_val);
    acc += pstd::len(&r);                           // +12

    // Reached for the calls, not for the value: nothing address-derived is accumulated.
    T* f = pstd::front(&r);
    T* b = pstd::back(&r);
    T* a0 = pstd::at(&r, 0);
    T* s0 = r[0];
    (void)f;
    (void)b;
    (void)a0;
    (void)s0;

    acc += ring_array_const_reads(&r);              // +12

    pstd::pop_front(&r);
    acc += pstd::len(&r);                           // +11
    pstd::pop_back(&r);
    acc += pstd::len(&r);                           // +10

    // Still wrapped (head is 13), so this takes the REBUILD path rather than the early out.
    // The span is read immediately: the push_back loop below grows the ring and invalidates
    // it, exactly as it would invalidate a `T*` into an Array.
    pstd::span<T> sp = pstd::make_contiguous(&r);
    acc += pstd::len(sp);                           // +10
    acc += pstd::capacity(&r);                      // +16, relinearize keeps the capacity

    // Crosses 16 on the last of these, doubling to 32.
    for (size_t i = 0; i < 7; ++i) pstd::push_back(&r, a_val);
    acc += pstd::len(&r);                           // +17
    acc += pstd::capacity(&r);                      // +32

    pstd::clear(&r);
    if (pstd::empty(&r)) acc += 1;                  // +1
    acc += pstd::len(&r);                           // +0
    acc += pstd::capacity(&r);                      // +32, clear keeps the block

    pstd::push_back(&r, a_val);
    acc += pstd::len(&r);                           // +1

    return acc;                                     // 179
}

}  // namespace pbench

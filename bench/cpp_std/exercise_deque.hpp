// exercise_deque.hpp -- the ONE C++ deque exerciser body, instantiated per element type.
//
// Same contract as exercise.hpp: a C++ header instantiates nothing on its own, and Phorm
// compiles every exported function for each specialization reached, so the C++ side has to
// reach the same API surface for the same element types or the two numbers measure different
// amounts of work. Every entry point is called for that reason, not for coverage.
//
// WHY THE LOOP BOUNDS ARE `_deque_block_cap<T>()` AND NOT A CONSTANT. A deque's interesting
// paths are the ones that cross a block boundary: _deque_ensure_block, the walk-back in
// push_front, and _deque_reallocate_map. A fixed 64-iteration loop like the Array exerciser's
// never leaves the first block for a small T (B is 1024 for int), so those paths would be
// INSTANTIATED but never RUN, and a port bug in them would not show up when the exerciser is
// run for its checksum. Sizing the loops off B crosses a boundary for every element type,
// and costs nothing: B is a compile-time constant on both sides.
//
// Kept in lockstep with exercise_deque.phorm: same operations, same order.
#include "deque.hpp"

#include <utility>

namespace pbench {

// The const readers, reached through a const receiver. A separate function rather than a
// `const deque<T> cd = d;` local (which is how exercise.hpp takes its const view of an
// Array): deque declares no copy constructor, so copying one would deep-copy the map and
// leave two deques owning one set of blocks. The Phorm side has exactly the same hazard, so
// taking the view by const pointer is the shape both can share.
template <class T>
size_t deque_const_reads(const pstd::deque<T>* d) {
    size_t acc = 0;
    const T* f = pstd::front(d);
    const T* b = pstd::back(d);
    const T* a0 = pstd::at(d, 0);
    const T* s0 = (*d)[0];
    acc += pstd::len(d);
    if (pstd::empty(d)) acc += 1;
    (void)f;
    (void)b;
    (void)a0;
    (void)s0;
    return acc;
}

template <class T>
size_t exercise_deque(const T& a_val, const T& b_val) {
    const size_t B = pstd::_deque_block_cap<T>();

    pstd::deque<T> d;

    // Past one block, so _deque_ensure_block runs for a second block and push_back's
    // map-bounds branch is reached.
    for (size_t i = 0; i < B + 8; ++i) {
        T* slot = pstd::push_back(&d);
        *slot = a_val;
    }

    // Walk BACKWARDS past the start of the map. first_block begins centred at
    // DEQUE_INITIAL_MAP / 2, so this reaches _deque_reallocate_map with add_at_front.
    for (size_t i = 0; i < B + 8; ++i) {
        T* slot = pstd::push_front(&d);
        *slot = b_val;
    }

    // The by-value convenience wrappers.
    pstd::push_back(&d, b_val);
    pstd::push_front(&d, a_val);

    size_t acc = 0;
    acc += pstd::len(&d);
    if (pstd::empty(&d)) acc += 1;

    T* f = pstd::front(&d);
    T* bk = pstd::back(&d);
    T* a1 = pstd::at(&d, 1);
    T* s1 = d[1];
    (void)f;
    (void)bk;
    (void)a1;
    (void)s1;

    acc += deque_const_reads(&d);

    // Drain from both ends, enough to free a block at each end and to leave the live range
    // off-centre for compact() below.
    for (size_t i = 0; i < 8; ++i) pstd::pop_front(&d);
    for (size_t i = 0; i < 8; ++i) pstd::pop_back(&d);
    acc += pstd::len(&d);

    pstd::compact(&d);
    acc += pstd::len(&d);

    pstd::clear(&d);
    if (pstd::empty(&d)) acc += 1;

    // A second round after clear: the blocks are gone but the map is not, which is the state
    // a drained-and-refilled queue is in and the one _deque_init must not re-initialize.
    for (size_t i = 0; i < 8; ++i) {
        T* slot = pstd::push_back(&d);
        *slot = a_val;
    }
    acc += pstd::len(&d);

    return acc;
}

}  // namespace pbench

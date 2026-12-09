// exercise.hpp -- the ONE C++ exerciser body, instantiated per element type.
//
// WHY AN EXERCISER AT ALL. A C++ header instantiates nothing on its own:
// `#include "array.hpp"` costs parsing and no template work, which would make the
// comparison meaningless. Phorm compiles every exported function for each specialization
// reached, so the C++ side has to reach the same API surface for the same element types.
// Every entry point is called below for that reason, not for coverage.
//
// WHY A SEPARATE HEADER. Three things instantiate this: the hand-written single point
// (array_tu.cpp), the fixed-cost baseline (baseline_tu.cpp, which includes it and
// instantiates nothing), and every generated rung of the element-type ladder
// (bench/cpp_std_compile.phorm). Four copies of a 50-line body that must stay identical
// across two languages is the divergence this corpus cannot survive: the moment the
// generated rungs exercise a different API surface than the hand-written point, the ladder
// and the single point stop measuring the same thing and nothing says so.
//
// Kept in lockstep with exercise.phorm: same operations, same order.
#include "array.hpp"

#include <utility>

namespace pbench {

template <class T>
size_t exercise(const T& a_val, const T& b_val) {
    pstd::Array<T> a;
    for (size_t i = 0; i < 64; ++i) pstd::push(a, a_val);

    T moved = b_val;
    pstd::push(a, std::move(moved));

    T* slot = pstd::push_empty(&a);
    *slot = b_val;

    pstd::reserve(a, 256);
    // Append from a SEPARATE source. `append(a, a.ptr, 8)` is self-referential: append
    // calls _grow, which reallocs and invalidates the very pointer it copies from.
    pstd::Array<T> src;
    for (size_t j = 0; j < 8; ++j) pstd::push(src, b_val);
    pstd::append(a, src.ptr, 8);
    pstd::resize(a, 40);
    pstd::insert(a, 3, b_val);
    pstd::erase_range(a, 10, 4);
    pstd::shrink_to_fit(a);

    pstd::Array<T> copy = a;                 // copy ctor
    pstd::Array<T> taken = std::move(copy);  // move ctor
    pstd::Array<T> assigned;
    assigned = taken;                        // copy assign
    pstd::Array<T> moved_into;
    moved_into = std::move(taken);           // move assign

    pstd::Array<T> joined = pstd::concat(a, assigned);
    pstd::insert_range(joined, 0, a);

    size_t acc = 0;
    acc += pstd::len(a) + pstd::capacity(a) + (pstd::empty(a) ? 1u : 0u);
    acc += pstd::len(joined) + pstd::len(moved_into);
    acc += pstd::find(a, b_val) == pstd::NPOS ? 1u : 0u;
    acc += pstd::contains(a, a_val) ? 1u : 0u;
    acc += (a == assigned) ? 1u : 0u;
    acc += (a != joined) ? 1u : 0u;

    if (!pstd::empty(a)) {
        // Accumulate NOTHING ADDRESS-DERIVED. Summing the returned pointers would make the
        // total vary with the allocator, across opt levels, and it could never equal the
        // Phorm side's. A checksum containing addresses is not a checksum, and the CHECKSUM
        // line exists precisely so the two languages can be shown to have computed the same
        // thing. The CALLS stay -- reaching the API is the point of the exerciser.
        //
        // Mirrors exercise.phorm's sequence exactly, including taking the const view as a
        // COPY rather than a reference. A reference is the idiomatic C++ spelling of a
        // read-only view, but it is not the same WORK, and `const Array<T> ca = a;` is what
        // the Phorm side does.
        acc += pstd::len(a) - 1;
        T* f = pstd::front(a);
        T* b = pstd::back(a);
        T* s = pstd::begin(a);
        T* e = pstd::end(a);
        acc += static_cast<size_t>(e - s);
        const pstd::Array<T> ca = a;
        const T* cf = pstd::at(ca, 0);
        const T* cb = pstd::back(ca);
        (void)f;
        (void)b;
        (void)cf;
        (void)cb;
    }

    pstd::swap(&a, &assigned);
    T popped = pstd::pop(a);
    (void)popped;
    // `erase` only after checking non-empty: the `pop` above can empty a short array, and
    // erasing from an empty one is a bounds violation, not a measurement.
    if (!pstd::empty(a)) {
        T erased = pstd::erase(a, 0);
        (void)erased;
    }
    pstd::clear(a);
    return acc;
}

}  // namespace pbench

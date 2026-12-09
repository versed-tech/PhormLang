// exercise_priority_queue.hpp -- the ONE C++ priority_queue exerciser body, instantiated per
// element type. Same contract as exercise_oset.hpp, whose shape it follows.
//
// TAKES THE ELEMENTS AS AN ARRAY, as exercise_oset and exercise_uset do and for the same
// reason: an ordered element type need not support arithmetic. The caller supplies 64 elements
// in INCREASING order.
//
// THE ORACLE IS THE POP ORDER, not a count of pushes. A priority queue that kept the right
// NUMBER of elements and lost the heap property would pass a length-only check, and that is
// exactly the failure a hand-written comparator causes. So the body drains the queue and
// COUNTS DESCENDING ADJACENT PAIRS: 64 distinct elements popped from a max-heap give 63.
//
// THE PUSHES GO IN SCRAMBLED, by a stride coprime with the count, so every element is visited
// exactly once and the sift-up path is driven in both directions.
//
// With 64 elements the body returns
//
//     327
//
// for EVERY element type. The derivation is spelled out in exercise_priority_queue.phorm and
// in README.md; the statements below carry the same per-term comments.
//
// Kept in lockstep with exercise_priority_queue.phorm: same operations, same order.
#include "array.hpp"
#include "priority_queue.hpp"

namespace pbench {

inline constexpr size_t PQ_N = 64;
// Coprime with 64 so the scrambled push order visits every element exactly once.
inline constexpr size_t PQ_STRIDE = 23;

template <class T>
size_t exercise_priority_queue(const pstd::Array<T>& elems) {
    size_t acc = 0;

    // Spelled with the explicit constructor call only to stay parallel with the Phorm twin,
    // where it is REQUIRED: a bare declaration there zero-initializes without running the
    // default constructor, leaving a null comparator closure. Here the bare form would be
    // identical.
    pstd::priority_queue<T> pq = pstd::priority_queue<T>();
    acc += pstd::len(&pq);                            // 0
    if (pstd::empty(&pq)) acc += 1;                   // +1

    for (size_t i = 0; i < PQ_N; ++i) {
        pstd::push(&pq, elems.ptr[(i * PQ_STRIDE) % PQ_N]);
    }
    acc += pstd::len(&pq);                            // +64
    if (pstd::is_valid(&pq)) acc += 1;                // +1

    // A max-heap's top is the LARGEST, which is the last of the increasing input.
    T* tp = pstd::top(&pq);
    if (*tp == elems.ptr[PQ_N - 1]) acc += 1;         // +1

    // Drain it. The pop ORDER is the real oracle -- see the header comment.
    size_t popped = 0;
    size_t in_order = 0;
    bool have_prev = false;
    T prev;
    while (!pstd::empty(&pq)) {
        T v = *pstd::top(&pq);
        // Descending: every element out is no greater than the one before it.
        if (have_prev && !(prev < v)) in_order += 1;
        prev = v;
        have_prev = true;
        popped += 1;
        pstd::pop(&pq);
    }
    acc += popped;                                    // +64
    acc += in_order;                                  // +63
    acc += pstd::len(&pq);                            // +0
    if (pstd::empty(&pq)) acc += 1;                   // +1

    // FLOYD'S CONSTRUCTION: adopt a whole array and heapify in one O(n) pass, rather than 64
    // pushes at O(n log n).
    pstd::Array<T> batch;
    for (size_t i = 0; i < PQ_N; ++i) pstd::push(batch, elems.ptr[i]);
    pstd::priority_queue<T> pq2(batch);
    acc += pstd::len(&pq2);                           // +64
    if (pstd::is_valid(&pq2)) acc += 1;               // +1

    pstd::clear(&pq2);
    if (pstd::empty(&pq2)) acc += 1;                  // +1
    acc += pstd::len(&pq2);                           // +0

    // A CUSTOM COMPARATOR, reversed, which makes this a MIN-heap. The reason the adaptor
    // exists: the comparator is bound to the container, so push and pop cannot disagree.
    pstd::priority_queue<T> pq3{pstd::closure<bool(T, T)>([](T a, T b) -> bool { return b < a; })};
    for (size_t i = 0; i < PQ_N; ++i) {
        pstd::push(&pq3, elems.ptr[(i * PQ_STRIDE) % PQ_N]);
    }
    acc += pstd::len(&pq3);                           // +64
    if (pstd::is_valid(&pq3)) acc += 1;               // +1
    // Under the reversed comparator the top is the SMALLEST.
    T* tp3 = pstd::top(&pq3);
    if (*tp3 == elems.ptr[0]) acc += 1;               // +1

    return acc;                                       // 327
}

}  // namespace pbench

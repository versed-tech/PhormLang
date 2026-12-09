// priority_queue.hpp -- the C++ port of scripts/modules/priority_queue.phorm, for
// COMPILE-TIME and EXECUTION comparison. A max-heap adaptor over Array<T>.
//
// WHAT THE ADAPTOR IS FOR, and it is not sugar: it BINDS THE COMPARATOR to the container. The
// heap operations take a comparator per call, so using them directly is a standing obligation
// to pass the SAME one every time -- push with `<` and pop with `>` and the heap silently
// stops being a heap, with no diagnostic and no crash, just wrong answers later. Storing it
// makes that unrepresentable.
//
// It is NOT a new data structure: the heap is still the array, and `priority_queue<T>` is
// `Array<T>` plus a closure.
//
// NO DESTRUCTOR, ON EITHER SIDE. Both members are managed, so the language destroys the
// elements, frees the block, and releases the closure environment. Copying deep-copies both
// halves, which is why closure.hpp has a real copy constructor rather than a shared pointer.
//
// THE COMPARATOR IS A CLOSURE, NOT A FUNCTION POINTER OR A TEMPLATE PARAMETER, and that is the
// interesting part of this row. std::priority_queue takes the comparator as a TYPE, so the
// comparison inlines and vanishes; this takes it as a VALUE, so every comparison is an
// indirect call through a code pointer. The Phorm source made that choice deliberately -- a
// comparator that captures is the common case worth supporting -- and porting it as a template
// parameter would have handed the C++ column an inlined integer compare where Phorm performs a
// call, which is the single biggest way this row could be made to lie.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"
#include "closure.hpp"
#include "heap.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace pstd {

template <class T>
struct priority_queue {
    Array<T> data;
    // A CLOSURE rather than a function pointer, because a comparator that captures is the
    // common case worth supporting. The cost is an environment allocation for the default `<`
    // comparator, which captures nothing -- see closure.hpp for why that cost is kept.
    closure<bool(T, T)> less;

    priority_queue() : data(), less([](T a, T b) -> bool { return a < b; }) {}

    explicit priority_queue(closure<bool(T, T)> cmp) : data(), less(cmp) {}

    // Adopt an existing array and heapify it in ONE pass. This is the constructor worth
    // having: Floyd's construction is O(n), where pushing the same elements one at a time is
    // O(n log n), so building from a batch is strictly cheaper than filling an empty queue.
    explicit priority_queue(const Array<T>& src)
        : data(src), less([](T a, T b) -> bool { return a < b; }) {
        make_heap(data, less);
    }

    priority_queue(const Array<T>& src, closure<bool(T, T)> cmp) : data(src), less(cmp) {
        make_heap(data, less);
    }
};

// --- size ------------------------------------------------------------------

template <class T>
size_t len(const priority_queue<T>* pq) {
    return len(pq->data);
}

template <class T>
bool empty(const priority_queue<T>* pq) {
    return len(pq->data) == 0;
}

template <class T>
size_t capacity(const priority_queue<T>* pq) {
    return capacity(pq->data);
}

template <class T>
void reserve(priority_queue<T>* pq, size_t n) {
    reserve(pq->data, n);
}

// --- the queue itself ------------------------------------------------------

// The highest-priority element under the stored comparator. Checked, because reading the top
// of an empty queue is a bug rather than an edge case.
template <class T>
T* top(priority_queue<T>* pq) {
    if (len(pq->data) == 0) {
        std::fprintf(stderr, "priority_queue top: queue is empty\n");
        std::abort();
    }
    return begin(pq->data);
}

// The const half of the pair: a const queue still has a top, it just cannot be written
// through.
template <class T>
const T* top(const priority_queue<T>* pq) {
    if (len(pq->data) == 0) {
        std::fprintf(stderr, "priority_queue top: queue is empty\n");
        std::abort();
    }
    return begin(pq->data);
}

template <class T>
void push(priority_queue<T>* pq, const T& val) {
    push(pq->data, val);
    push_heap(pq->data, pq->less);
}

// Removes the top. Returns void rather than the element, matching ring_array and small_array:
// array's value-returning `pop` copies the element out and then has to destroy the slot
// anyway, and its own comment records the leak that came from believing the copy took
// ownership. Read it with `top()` first.
template <class T>
void pop(priority_queue<T>* pq) {
    if (len(pq->data) == 0) return;
    // pop_heap parks the maximum at the END and re-heapifies the rest, so removing it is the
    // array's own pop. That split is exactly why pop_heap does not shrink.
    pop_heap(pq->data, pq->less);
    pop(pq->data);
}

template <class T>
void clear(priority_queue<T>* pq) {
    clear(pq->data);
}

// Whether the backing array still satisfies the heap invariant under the stored comparator.
// For tests and assertions; a correct queue can never return false.
template <class T>
bool is_valid(const priority_queue<T>* pq) {
    return is_heap(pq->data, pq->less);
}

}  // namespace pstd

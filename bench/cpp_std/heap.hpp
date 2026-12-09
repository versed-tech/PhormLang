// heap.hpp -- the heap operations of scripts/modules/algorithm.phorm, for COMPILE-TIME and
// EXECUTION comparison. What `priority_queue` is an adaptor over.
//
// NOT std::make_heap and friends, for the reason the whole corpus is hand-ported: the
// standard algorithms are a different program with a different comparison schedule, and this
// row exists to measure THIS one. Reaching for <algorithm> would also drag a large header onto
// the compile axis that the Phorm side does not pay in the same shape.
//
// A PARTIAL PORT, deliberately, and this is the one place the corpus's usual "same includes as
// the imports" rule cannot hold exactly. `priority_queue.phorm` says `import algorithm;`,
// which is a 735-line module: sort, introsort, the median-of-three machinery, the search and
// partition family. Only the heap section is reproduced here, because only the heap section is
// what priority_queue calls. The compile-axis consequence is stated rather than papered over
// in bench/cpp_std/README.md -- the Phorm column pays for whatever of `algorithm` its import
// actually compiles, and this header is smaller than that.
//
// THE ALGORITHM IS libstdc++'s `__adjust_heap` SHAPE, NOT THE OBVIOUS SIFT-DOWN, and the
// difference is the point of porting it faithfully. The obvious sift-down compares the moved
// element against both children at every level: TWO comparisons per level. This ignores the
// moved element entirely, walks the HOLE to the bottom at ONE comparison per level (only
// "which child is larger"), then sifts the value back up from there. The moved element came
// from the bottom of the heap, so it usually belongs near the bottom and the sift-up
// terminates almost immediately. Roughly halves the comparison count -- which matters more on
// the Phorm side, where a comparator is frequently a closure and a comparison is an indirect
// call rather than an inlined integer compare.
//
// NO `is_pointer<T>()` BRANCHES. Phorm needs `*dst =@ v` for a pointer element type because
// plain `=` auto-derefs; C++ has no auto-deref, so `*dst = v` is already the pointer store.
// Same divergence ring_array.hpp records.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"

#include <cstddef>

namespace pstd {

// Sift `val` UP from `hole` toward `top`, moving parents down into the hole as it rises.
// Shared by push_heap and the tail of _heap_adjust_c -- one definition of "rise to your
// level", not two.
//
// Takes `val` by value rather than reading it from the array because the caller has already
// lifted it out: the slot it came from is about to be overwritten by the element moving down.
template <class E, class C>
void _heap_sift_up_c(Array<E>& arr, size_t hole, size_t top, E val, const C& less) {
    while (hole > top) {
        // Guarded by `hole > top`, so hole >= 1 and this cannot underflow.
        size_t parent = (hole - 1) / 2;
        E p = arr.ptr[parent];
        if (!less(p, val)) break;
        begin(arr)[hole] = p;
        hole = parent;
    }
    begin(arr)[hole] = val;
}

// Re-establish the heap property for `val` placed at `hole`, over the range [0, n).
// REQUIRES n >= 1.
template <class E, class C>
void _heap_adjust_c(Array<E>& arr, size_t hole, size_t n, E val, const C& less) {
    size_t top = hole;
    size_t second = hole;
    // Descend to the larger child while a RIGHT child exists.
    while (second < (n - 1) / 2) {
        second = 2 * (second + 1);
        E a = arr.ptr[second];
        E b = arr.ptr[second - 1];
        if (less(a, b)) --second;
        E c = arr.ptr[second];
        begin(arr)[hole] = c;
        hole = second;
    }
    // An EVEN-length heap has one node with a left child and no right one, so the loop above
    // (which needs both) stops one level short of it. Drop through that last single-child
    // level by hand.
    if ((n & 1) == 0 && second == (n - 2) / 2) {
        second = 2 * (second + 1);
        E c = arr.ptr[second - 1];
        begin(arr)[hole] = c;
        hole = second - 1;
    }
    _heap_sift_up_c(arr, hole, top, val, less);
}

// pop_heap over the PREFIX [0, n) rather than the whole array -- the form sort_heap needs,
// since it shrinks the heap while leaving the popped maxima behind it.
template <class E, class C>
void _pop_heap_n_c(Array<E>& arr, size_t n, const C& less) {
    if (n < 2) return;
    // Lift the last element out, move the maximum into the slot it vacated, and re-heapify the
    // remaining [0, n-1) around the lifted value.
    E val = arr.ptr[n - 1];
    E maxv = arr.ptr[0];
    begin(arr)[n - 1] = maxv;
    _heap_adjust_c(arr, 0, n - 1, val, less);
}

// Rearrange an arbitrary array into heap order, O(n).
//
// FLOYD'S CONSTRUCTION, not n repeated pushes. Adding n elements one at a time costs n log n;
// starting at the last node that HAS a child, `(n-2)/2`, and sifting down from each index back
// to 0 is LINEAR -- sift-down cost is bounded by a node's HEIGHT, and a binary tree is mostly
// leaves (half the nodes have height 0, a quarter height 1, and the series converges).
template <class E, class C>
void make_heap(Array<E>& arr, const C& less) {
    size_t n = len(arr);
    if (n < 2) return;
    size_t i = (n - 2) / 2 + 1;
    while (i > 0) {
        --i;
        E val = arr.ptr[i];
        _heap_adjust_c(arr, i, n, val, less);
    }
}

// The last element was just appended; sift it up into place. O(log n).
template <class E, class C>
void push_heap(Array<E>& arr, const C& less) {
    size_t n = len(arr);
    if (n < 2) return;
    size_t hole = n - 1;
    E val = arr.ptr[hole];
    _heap_sift_up_c(arr, hole, 0, val, less);
}

// Move the maximum to the END and re-heapify the rest. O(log n). Does NOT shrink the array --
// follow with `pop(arr)` to remove the element it parked there. That convention is what makes
// sort_heap fall out for free.
template <class E, class C>
void pop_heap(Array<E>& arr, const C& less) {
    _pop_heap_n_c(arr, len(arr), less);
}

// Repeatedly pop, leaving the array sorted ASCENDING in place. O(n log n). This is heapsort.
template <class E, class C>
void sort_heap(Array<E>& arr, const C& less) {
    size_t n = len(arr);
    while (n > 1) {
        _pop_heap_n_c(arr, n, less);
        --n;
    }
}

// Check the invariant. O(n). For tests and assertions.
template <class E, class C>
bool is_heap(const Array<E>& arr, const C& less) {
    size_t n = len(arr);
    size_t child = 1;
    while (child < n) {
        size_t parent = (child - 1) / 2;
        E p = arr.ptr[parent];
        E c = arr.ptr[child];
        if (less(p, c)) return false;
        ++child;
    }
    return true;
}

}  // namespace pstd

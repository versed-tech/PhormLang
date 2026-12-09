// span.hpp -- a C++ port of scripts/modules/span.phorm, for compile-time and codegen
// comparison. A non-owning view of contiguous elements: a pointer and a length.
//
// Port of the PHORM SOURCE SHAPE: thin struct, free functions, the same constructor set and
// the same clamping `subspan`. Deliberately NOT `std::span`, which has a different API and,
// more importantly, a different const model -- see divergence 17.
//
// WHAT IT ADDS TO THE CORPUS: the first NON-OWNING container, and by far the cheapest. It
// allocates nothing, destroys nothing, and every accessor is a load or a pointer add, so it
// isolates pure call-and-index codegen with no allocator, no growth policy and no cleanup
// anywhere in the picture. Every other module in the corpus mixes those in.
//
// DIVERGENCE 17: PHORM NEEDS ONE TYPE HERE AND C++ NEEDS TWO, and this port has only the one.
// Phorm's `const` is TRANSITIVE -- it reaches through the struct's pointer field -- so
// `const span<T>` IS the read-only view and the read-only half of the API takes exactly that.
// C++'s `const std::span<T>` only stops you reassigning the span and still permits writes
// through it, which is why the standard library needs `span<const T>` as a separate type.
//
// The consequence for this port is worth stating plainly: the const-taking accessors below
// mirror the Phorm source's SIGNATURES, but they do not carry the Phorm source's GUARANTEE.
// A `const span<T>&` here cannot stop a caller writing through `data()`. Nothing in this
// corpus depends on that guarantee -- it measures compile time and codegen, not safety -- but
// the port is an API-shape mirror at this one point rather than a semantic one.

#pragma once

#include "array.hpp"

#include <cstddef>

namespace pstd {

template <class T>
struct span {
    using element_type = T;
    T* ptr;
    size_t length;

    span() : ptr(nullptr), length(0) {}
    span(const span& src) : ptr(src.ptr), length(src.length) {}
    span& operator=(const span& src) { ptr = src.ptr; length = src.length; return *this; }

    // The explicit form. `n` is taken on trust -- this is the raw-pointer escape hatch, and
    // nothing here can check it.
    span(T* p, size_t n) : ptr(p), length(n) {}

    // From an owning Array<T>. Takes a REFERENCE, never a temporary: the view would outlive
    // the array. LLVM hit this hard enough to delete ArrayRef's rvalue-vector constructor,
    // and the `= delete` below is that lesson made mechanical -- C++ can express the ban the
    // Phorm source can only state in a comment.
    span(Array<T>& a) : ptr(a.ptr), length(len(a)) {}
    span(Array<T>&&) = delete;

    // From a fixed-size C array, the counterpart to Phorm's `T<N>*` buffer constructor. Takes
    // a POINTER TO THE ARRAY, not the array by value, for the same reason the Phorm source
    // does: a by-value buffer parameter would be the callee's copy and the returned span
    // would point into a frame that is gone on return.
    template <size_t N>
    explicit span(T (*buf)[N]) : ptr(&(*buf)[0]), length(N) {}

    // DIVERGENCE 4 again: operator[] must be a non-static member in C++, where span.phorm
    // exports it as a free operator. Returns T* and lets the caller deref, exactly as the
    // Phorm source does so `sp[i] = x` writes THROUGH the view. Non-const on purpose: reads
    // on a const span go through `at`.
    T* operator[](size_t i) { return ptr + i; }
};

// --- core accessors ---------------------------------------------------------
//
// These take a const span, which in the Phorm source is what lets one definition serve both a
// const and a non-const span. See divergence 17 for what that does and does not guarantee
// here.

template <class T>
size_t len(const span<T>& sp) { return sp.length; }

template <class T>
bool empty(const span<T>& sp) { return sp.length == 0; }

template <class T>
T at(const span<T>& sp, size_t i) { return sp.ptr[i]; }

template <class T>
T front(const span<T>& sp) { return sp.ptr[0]; }

template <class T>
T back(const span<T>& sp) { return sp.ptr[sp.length - 1]; }

// `data` deliberately takes a NON-const span and returns a writable T*. Handing a mutable
// pointer out of a const span is the one thing the Phorm design exists to prevent.
template <class T>
T* data(span<T>& sp) { return sp.ptr; }

// --- slicing (zero-copy) ----------------------------------------------------
//
// Mirrors string_view's substr: an out-of-range start yields an EMPTY view rather than an
// error, and a length is clamped to what remains. Non-const, because a sub-view aliases the
// same storage.

template <class T>
span<T> subspan(span<T>& sp, size_t start) {
    span<T> out;
    if (start >= sp.length) { out.ptr = nullptr; out.length = 0; return out; }
    out.ptr = sp.ptr + start;
    out.length = sp.length - start;
    return out;
}

template <class T>
span<T> subspan(span<T>& sp, size_t start, size_t n) {
    span<T> out;
    if (start >= sp.length) { out.ptr = nullptr; out.length = 0; return out; }
    if (start + n > sp.length) { n = sp.length - start; }
    out.ptr = sp.ptr + start;
    out.length = n;
    return out;
}

}  // namespace pstd

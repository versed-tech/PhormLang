// thin_array.hpp -- C++ port of scripts/modules/thin_array.phorm.
//
// ThinArray<T> is a dynamic array that is ONE POINTER. Length and capacity live in a
// 16-byte header in front of the elements, so the handle is 8 bytes:
//   [ptr - 16]: capacity (size_t)
//   [ptr -  8]: length   (size_t)
//   [ptr +  0]: first element
//
// Array<T> keeps { ptr, length, capacity } in the struct (array.hpp). ThinArray is for the
// one place 8 bytes is the point: the heap arm
// of a union packed next to an inline buffer -- pstring (string.hpp) and small_array. A null
// `ptr` is the empty array; the block is allocated on first growth.
//
// FIDELITY RULE (README): port the Phorm source shape. The API is exactly the module's --
// len, capacity, _set_size, _grow, reserve, begin, push_empty, the copy constructor and the
// destructor -- as free functions. C++ needs the move constructor and the assignments
// spelled out; Phorm's are the bitwise move every value has.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "array.hpp"   // alloc_zeroed, is_relocatable_v

namespace pstd {

template <class T>
struct ThinArray {
    using element_type = T;
    T* ptr = nullptr;

    // Zero-initialized, as a Phorm `ThinArray<T> a;` is: no block until the first growth.
    ThinArray() = default;
    // Copy ctor: deep copies the block, element-wise when T owns anything.
    ThinArray(const ThinArray& src);
    ThinArray(ThinArray&& src) noexcept : ptr(src.ptr) { src.ptr = nullptr; }

    ThinArray& operator=(const ThinArray& src);
    ThinArray& operator=(ThinArray&& src) noexcept;

    ~ThinArray();
};

template <class T>
size_t len(const ThinArray<T>& arr) {
    if (arr.ptr == nullptr) return 0;
    return *reinterpret_cast<const size_t*>(reinterpret_cast<const unsigned char*>(arr.ptr) - 8);
}

template <class T>
size_t capacity(const ThinArray<T>& arr) {
    if (arr.ptr == nullptr) return 0;
    return *reinterpret_cast<const size_t*>(reinterpret_cast<const unsigned char*>(arr.ptr) - 16);
}

// Writes through the block, so `arr` must already have one.
template <class T>
void _set_size(ThinArray<T>& arr, size_t n) {
    *reinterpret_cast<size_t*>(reinterpret_cast<unsigned char*>(arr.ptr) - 8) = n;
}

// Grow to hold at least `min_cap` elements; the added capacity is zero-filled (zero bytes
// are the destruction-safe state of every owning type).
template <class T>
void _grow(ThinArray<T>& arr, size_t min_cap) {
    static_assert(is_relocatable_v<T>,
                  "ThinArray element type is PINNED: growth reallocs, which would move it");
    const size_t cur_cap = capacity(arr);
    if (min_cap <= cur_cap) return;
    size_t new_cap = cur_cap * 2;
    if (new_cap < min_cap) new_cap = min_cap;
    if (new_cap < 4) new_cap = 4;
    const size_t sz = len(arr);
    unsigned char* old_block = nullptr;
    if (arr.ptr != nullptr) old_block = reinterpret_cast<unsigned char*>(arr.ptr) - 16;
    unsigned char* new_block =
        static_cast<unsigned char*>(std::realloc(old_block, 16 + new_cap * sizeof(T)));
    std::memset(new_block + 16 + cur_cap * sizeof(T), 0, (new_cap - cur_cap) * sizeof(T));
    *reinterpret_cast<size_t*>(new_block) = new_cap;
    *reinterpret_cast<size_t*>(new_block + 8) = sz;
    arr.ptr = reinterpret_cast<T*>(new_block + 16);
}

template <class T>
size_t reserve(ThinArray<T>& arr, size_t new_cap) {
    _grow(arr, new_cap);
    return capacity(arr);
}

// The const/mutable pair, as array.hpp's pointer readers: a const receiver yields a const
// pointer (small_array's const `data()` reads through one).
template <class T>
T* begin(ThinArray<T>& arr) { return arr.ptr; }

template <class T>
const T* begin(const ThinArray<T>& arr) { return arr.ptr; }

// Grow by one zeroed slot and return it.
template <class T>
T* push_empty(ThinArray<T>* arr) {
    const size_t sz = len(*arr);
    _grow(*arr, sz + 1);
    _set_size(*arr, sz + 1);
    return arr->ptr + sz;
}

template <class T>
ThinArray<T>::ThinArray(const ThinArray<T>& src) {
    const size_t cap = capacity(src);
    if (cap == 0) return;
    const size_t sz = len(src);
    unsigned char* block = alloc_zeroed(16 + cap * sizeof(T));
    *reinterpret_cast<size_t*>(block) = cap;
    *reinterpret_cast<size_t*>(block + 8) = sz;
    ptr = reinterpret_cast<T*>(block + 16);
    if constexpr (!std::is_trivially_copyable_v<T>) {
        for (size_t i = 0; i < sz; ++i) ptr[i] = src.ptr[i];
    } else {
        std::memcpy(ptr, src.ptr, sz * sizeof(T));
    }
}

template <class T>
ThinArray<T>& ThinArray<T>::operator=(const ThinArray<T>& src) {
    if (this != &src) {
        ThinArray<T> tmp(src);
        T* t = ptr;
        ptr = tmp.ptr;
        tmp.ptr = t;
    }
    return *this;
}

template <class T>
ThinArray<T>& ThinArray<T>::operator=(ThinArray<T>&& src) noexcept {
    if (this != &src) {
        T* t = ptr;
        ptr = src.ptr;
        src.ptr = t;
    }
    return *this;
}

template <class T>
ThinArray<T>::~ThinArray() {
    if (ptr != nullptr) {
        if constexpr (!std::is_trivially_destructible_v<T>) {
            const size_t sz = len(*this);
            for (size_t i = 0; i < sz; ++i) ptr[i].~T();
        }
        std::free(reinterpret_cast<unsigned char*>(ptr) - 16);
        // A repeat drop must be a null drop (see Array's destructor).
        ptr = nullptr;
    }
}

}  // namespace pstd

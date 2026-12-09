// array.hpp -- C++ port of scripts/modules/array.phorm, for COMPILE-TIME comparison.
//
// WHAT THIS IS FOR. A generated identical-body C twin of `int`-only code cannot exercise
// the passes that dominate real Phorm code: DropElaboration is ~0 on such a corpus and
// 24.7 ms on std+ast. A port of the std
// containers is the missing shape -- generics, RAII, copy/move, real register pressure.
//
// FIDELITY RULE: port the PHORM SOURCE SHAPE, use C++ idioms only where they carry the
// same meaning. `Array<T>` is 24 bytes, { ptr, length, capacity }, all in the struct, and
// `ptr` is the allocation itself; all-zero is the empty array, as in array.phorm. The
// one-pointer layout, length and capacity in a header before the elements, is
// ThinArray<T> (thin_array.hpp), which
// pstring and small_array keep for their union heap arm, as the Phorm sources do.
//
// Where C++ genuinely owns the idiom, it is used: constructors/destructor are members
// (Phorm's are free functions named after the type, but the lowering is the same hidden
// receiver), `#if (...)` comptime branches become `if constexpr`, `#assert` becomes
// `static_assert`. Everything else stays a FREE function, matching Phorm's UFCS API --
// which also keeps the overload-resolution load on the compiler comparable.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <type_traits>
#include <utility>

namespace pstd {

// Sentinel for "not found" (max size_t), as in array.phorm.
inline constexpr size_t NPOS = static_cast<size_t>(0) - 1;

// Minimum capacity for all Array<T> allocations.
inline constexpr size_t ARRAY_MIN_CAP = 4;

// Phorm's `alloc` is malloc + memset(0): several constructors rely on the block being
// zero-filled so a copy-ASSIGN into a fresh slot tears down an empty/null T rather than
// garbage. Keeping that property is load-bearing, not incidental.
unsigned char* alloc_zeroed(size_t bytes) {
    unsigned char* p = static_cast<unsigned char*>(std::malloc(bytes));
    if (p) std::memset(p, 0, bytes);
    return p;
}

// `is_relocatable<T>()` in Phorm: growth reallocs, which moves every live element
// without calling anything, so a PINNED type cannot live in an Array. The C++ stand-in
// is trivial relocatability; a type with a throwing/observing move is the pinned case.
template <class T>
inline constexpr bool is_relocatable_v =
    std::is_trivially_move_constructible_v<T> || std::is_move_constructible_v<T>;

// =============================================================================
// Array<T> -- the element pointer, the length and the capacity, all in the struct.
// `ptr` is the allocation itself, so the elements start on the allocator's alignment.
// All-zero is the empty array (no block); a block is never shared.
// =============================================================================
template <class T>
struct Array {
    using element_type = T;
    T* ptr = nullptr;
    size_t length = 0;
    size_t capacity = 0;

    // Default ctor: allocates a minimum block, as array.phorm does.
    Array();
    // Copy ctor: deep copy. An empty source (no block) gives an empty copy rather than a
    // zero-byte block; push/reserve allocate lazily.
    Array(const Array& src);
    // Move ctor: take ownership, leave the source empty.
    Array(Array&& src) noexcept : ptr(src.ptr), length(src.length), capacity(src.capacity) {
        src.ptr = nullptr;
        src.length = 0;
        src.capacity = 0;
    }
    // From a raw (data, count) pair. A count of 0 is the empty array.
    Array(const T* data, size_t count);

    Array& operator=(const Array& src);
    Array& operator=(Array&& src) noexcept;

    ~Array();
};

// --- Metadata accessors (by value -- read-only) -----------------------------
//
// A reader returning a VALUE needs only one definition: in Phorm adding const to an
// argument is implicit, so a mutable receiver binds to the const one. In C++ the
// equivalent is a const reference parameter.

template <class T>
size_t len(const Array<T>& arr) { return arr.length; }

template <class T>
size_t capacity(const Array<T>& arr) { return arr.capacity; }

template <class T>
bool empty(const Array<T>& arr) { return len(arr) == 0; }

template <class T>
void _set_size(Array<T>& arr, size_t n) { arr.length = n; }

// Fast O(1) swap: the three fields. Overrides the general three-memcpy swap for the same
// reason array.phorm does -- it matters in loops that double-buffer per iteration.
template <class T>
void swap(Array<T>* a, Array<T>* b) {
    T* t = a->ptr;
    a->ptr = b->ptr;
    b->ptr = t;
    const size_t n = a->length;
    a->length = b->length;
    b->length = n;
    const size_t c = a->capacity;
    a->capacity = b->capacity;
    b->capacity = c;
}

// Free the block WITHOUT destroying any element, and leave `arr` empty. For a caller that
// has already relocated every element out (a hash table's rehash).
template <class T>
void _free_storage(Array<T>& arr) {
    if (arr.ptr != nullptr) std::free(arr.ptr);
    arr.ptr = nullptr;
    arr.length = 0;
    arr.capacity = 0;
}

// --- Growth ----------------------------------------------------------------

// Grow WITHOUT zero-filling the new capacity. The caller must write every new slot
// before reading it. This is the primitive `_grow` builds on.
template <class T>
void _grow_uninit(Array<T>& arr, size_t min_cap) {
    static_assert(is_relocatable_v<T>,
                  "Array element type is PINNED: array growth reallocs, which would move it");
    size_t cur_cap = capacity(arr);
    if (min_cap <= cur_cap) return;
    size_t new_cap = cur_cap * 2;
    if (new_cap < min_cap) new_cap = min_cap;
    if (new_cap < ARRAY_MIN_CAP) new_cap = ARRAY_MIN_CAP;
    arr.ptr = static_cast<T*>(std::realloc(static_cast<void*>(arr.ptr), new_cap * sizeof(T)));
    arr.capacity = new_cap;
}

// Ensure capacity; newly added slots are ZERO-FILLED so `*slot = val` into a fresh slot
// can rely on the old bytes being a destruction-safe state (null ptr / empty container).
template <class T>
void _grow(Array<T>& arr, size_t min_cap) {
    size_t old_cap = capacity(arr);
    if (min_cap <= old_cap) return;
    _grow_uninit(arr, min_cap);
    size_t new_cap = capacity(arr);
    size_t elem_size = sizeof(T);
    std::memset(reinterpret_cast<unsigned char*>(arr.ptr) + old_cap * elem_size, 0,
                (new_cap - old_cap) * elem_size);
}

// --- Element shifting ------------------------------------------------------
//
// THE ONE DELIBERATE FORK FROM THE PHORM SOURCE. array.phorm shifts with a raw `memmove`
// in insert/erase/erase_range/insert_range, and that is SOUND there: `Array<T>` enforces
// `is_relocatable<T>()` at every growth site, so moving an element by raw bytes is legal
// by construction. C++ has no such guarantee before P1144 trivial relocatability, and both
// g++ and clang diagnose `memmove` on a non-trivially-copyable type (clang errors).
//
// So: memmove for trivially-copyable T -- byte-identical to the original -- and a
// move-assign shift otherwise, which is what std::vector::insert does. ONE primitive with
// four callers rather than the same `if constexpr` written out four times, because four
// copies of a branch is the divergence bug waiting to happen.
template <class T>
void _shift_right(T* base, size_t from, size_t count, size_t by) {
    if (count == 0 || by == 0) return;
    if constexpr (std::is_trivially_copyable_v<T>) {
        std::memmove(base + from + by, base + from, count * sizeof(T));
    } else {
        for (size_t i = count; i-- > 0;) base[from + by + i] = std::move(base[from + i]);
    }
}

template <class T>
void _shift_left(T* base, size_t from, size_t count, size_t by) {
    if (count == 0 || by == 0) return;
    if constexpr (std::is_trivially_copyable_v<T>) {
        std::memmove(base + from - by, base + from, count * sizeof(T));
    } else {
        for (size_t i = 0; i < count; ++i) base[from - by + i] = std::move(base[from + i]);
    }
}

// --- Constructors / destructor ---------------------------------------------

template <class T>
Array<T>::Array() {
    static_assert(is_relocatable_v<T>,
                  "Array element type is PINNED and cannot be stored in an Array");
    ptr = reinterpret_cast<T*>(alloc_zeroed(ARRAY_MIN_CAP * sizeof(T)));
    capacity = ARRAY_MIN_CAP;
}

template <class T>
Array<T>::Array(const Array<T>& src) {
    // The fields, not len()/capacity(): inside a member the field `capacity` hides the
    // free function.
    size_t sz = src.length;
    size_t cap = src.capacity;
    // Empty source (no block): the copy is empty too (see the comment on the declaration).
    if (cap == 0) return;
    size_t elem_size = sizeof(T);
    T* new_ptr = reinterpret_cast<T*>(alloc_zeroed(cap * elem_size));
    ptr = new_ptr;
    length = sz;
    capacity = cap;
    if (sz > 0) {
        // Per-element assign when T has a user copy ctor (it may run custom logic) or
        // transitively owns heap (a memcpy would alias inner pointers and double-free at
        // scope exit). memcpy only when neither holds. Phorm spells the condition
        // `has_copy_constructor<T>() || needs_cleanup<T>()`.
        if constexpr (!std::is_trivially_copyable_v<T>) {
            for (size_t i = 0; i < sz; ++i) new_ptr[i] = src.ptr[i];
        } else {
            std::memcpy(new_ptr, src.ptr, sz * elem_size);
        }
    }
}

template <class T>
Array<T>::Array(const T* data, size_t count) {
    if (count == 0) return;
    size_t elem_size = sizeof(T);
    T* new_ptr = reinterpret_cast<T*>(alloc_zeroed(count * elem_size));
    ptr = new_ptr;
    length = count;
    capacity = count;
    if constexpr (!std::is_trivially_copyable_v<T>) {
        for (size_t i = 0; i < count; ++i) new_ptr[i] = data[i];
    } else {
        std::memcpy(new_ptr, data, count * elem_size);
    }
}

template <class T>
Array<T>& Array<T>::operator=(const Array<T>& src) {
    if (this != &src) { Array<T> tmp(src); swap(this, &tmp); }
    return *this;
}

template <class T>
Array<T>& Array<T>::operator=(Array<T>&& src) noexcept {
    if (this != &src) { swap(this, &src); }
    return *this;
}

template <class T>
Array<T>::~Array() {
    if (ptr != nullptr) {
        // needs_cleanup, not has_destructor: a composite element with no user dtor may
        // still own heap through its fields.
        if constexpr (!std::is_trivially_destructible_v<T>) {
            size_t sz = length;
            for (size_t i = 0; i < sz; ++i) ptr[i].~T();
        }
        std::free(static_cast<void*>(ptr));
        length = 0;
        capacity = 0;
        // A REPEAT DROP MUST BE A NULL-DROP. Guarding on non-null above is only half the
        // contract: without clearing, the guard sees the stale value and frees twice.
        ptr = nullptr;
    }
}

// --- Mutators --------------------------------------------------------------

template <class T>
size_t push(Array<T>& arr, const T& val) {
    size_t sz = len(arr);
    _grow(arr, sz + 1);
    arr.ptr[sz] = val;
    _set_size(arr, sz + 1);
    return sz + 1;
}

template <class T>
size_t push(Array<T>& arr, T&& val) {
    size_t sz = len(arr);
    _grow(arr, sz + 1);
    arr.ptr[sz] = std::move(val);
    _set_size(arr, sz + 1);
    return sz + 1;
}

// Returns a pointer to zeroed storage for construct-in-place.
template <class T>
T* push_empty(Array<T>* arr) {
    size_t sz = len(*arr);
    _grow(*arr, sz + 1);
    _set_size(*arr, sz + 1);
    return arr->ptr + sz;
}

template <class T>
size_t reserve(Array<T>& arr, size_t new_cap) {
    _grow(arr, new_cap);
    return capacity(arr);
}

template <class T>
size_t append(Array<T>& arr, const T* src, size_t n) {
    size_t sz = len(arr);
    if (n == 0) return sz;
    _grow(arr, sz + n);
    if constexpr (!std::is_trivially_copyable_v<T>) {
        for (size_t i = 0; i < n; ++i) arr.ptr[sz + i] = src[i];
    } else {
        std::memcpy(arr.ptr + sz, src, n * sizeof(T));
    }
    _set_size(arr, sz + n);
    return sz + n;
}

// Returns the OLD length, as array.phorm's resize does.
template <class T>
size_t resize(Array<T>& arr, size_t new_len) {
    size_t sz = len(arr);
    if constexpr (!std::is_trivially_destructible_v<T>) {
        if (new_len < sz) {
            for (size_t i = new_len; i < sz; ++i) arr.ptr[i].~T();
            // ZERO THE VACATED SLOTS, as array.phorm's resize does. Omitting this and
            // relying on ~Array() setting `ptr = nullptr` is the one place a C++ port CANNOT
            // borrow Phorm's reasoning: that assignment is a DEAD STORE at the end of a
            // destructor, and the optimizer may delete it. gcc does, from -O1, and the
            // exerciser then corrupts the heap at -O1 and -O2 while running clean at -O0.
            //
            // The stale freed pointer then survives in the slot, _shift_right's move-assign
            // (a swap) carries it back into the live region, and the next assignment over it
            // frees it a second time. Phorm needs no such
            // care because a repeat drop there is a NULL-DROP by language rule; C++ gives no
            // such guarantee, so the memset IS the mechanism rather than a belt-and-braces.
            std::memset(reinterpret_cast<unsigned char*>(arr.ptr + new_len), 0,
                        (sz - new_len) * sizeof(T));
        }
    }
    _grow(arr, new_len);
    if (new_len > sz) {
        std::memset(reinterpret_cast<unsigned char*>(arr.ptr + sz), 0, (new_len - sz) * sizeof(T));
    }
    _set_size(arr, new_len);
    return sz;
}

template <class T>
size_t insert(Array<T>& arr, size_t index, const T& val) {
    size_t sz = len(arr);
    _grow(arr, sz + 1);
    if (index < sz) {
        _shift_right(arr.ptr, index, sz - index, 1);
    }
    arr.ptr[index] = val;
    _set_size(arr, sz + 1);
    return sz + 1;
}

template <class T>
T pop(Array<T>& arr) {
    size_t sz = len(arr);
    T out = std::move(arr.ptr[sz - 1]);
    if constexpr (!std::is_trivially_destructible_v<T>) {
        std::memset(reinterpret_cast<unsigned char*>(arr.ptr + (sz - 1)), 0, sizeof(T));
    }
    _set_size(arr, sz - 1);
    return out;
}

// Returns the OLD length, as array.phorm's clear does.
template <class T>
size_t clear(Array<T>& arr) {
    size_t old_sz = len(arr);
    if (arr.ptr != nullptr) {
        if constexpr (!std::is_trivially_destructible_v<T>) {
            for (size_t i = 0; i < old_sz; ++i) arr.ptr[i].~T();
            std::memset(reinterpret_cast<unsigned char*>(arr.ptr), 0, old_sz * sizeof(T));
        }
        _set_size(arr, 0);
    }
    return old_sz;
}

template <class T>
T erase(Array<T>& arr, size_t index) {
    size_t sz = len(arr);
    T out = std::move(arr.ptr[index]);
    if (index + 1 < sz) {
        _shift_left(arr.ptr, index + 1, sz - index - 1, 1);
    }
    if constexpr (!std::is_trivially_destructible_v<T>) {
        std::memset(reinterpret_cast<unsigned char*>(arr.ptr + (sz - 1)), 0, sizeof(T));
    }
    _set_size(arr, sz - 1);
    return out;
}

template <class T>
size_t erase_range(Array<T>& arr, size_t first, size_t count) {
    size_t sz = len(arr);
    if (first >= sz || count == 0) return sz;
    size_t n = count;
    if (first + n > sz) n = sz - first;
    if constexpr (!std::is_trivially_destructible_v<T>) {
        for (size_t i = 0; i < n; ++i) arr.ptr[first + i].~T();
    }
    size_t tail = sz - first - n;
    if (tail > 0) {
        _shift_left(arr.ptr, first + n, tail, n);
    }
    if constexpr (!std::is_trivially_destructible_v<T>) {
        std::memset(reinterpret_cast<unsigned char*>(arr.ptr + (sz - n)), 0, n * sizeof(T));
    }
    _set_size(arr, sz - n);
    return sz - n;
}

// An index past the end is CLAMPED to the end, as insert_range does in array.phorm.
template <class T>
size_t insert_range(Array<T>& arr, size_t index, const Array<T>& src) {
    size_t add = len(src);
    size_t sz = len(arr);
    if (add == 0) return sz;
    size_t at_ = index > sz ? sz : index;
    _grow(arr, sz + add);
    size_t tail = sz - at_;
    if (tail > 0) {
        _shift_right(arr.ptr, at_, tail, add);
    }
    if constexpr (!std::is_trivially_copyable_v<T>) {
        for (size_t i = 0; i < add; ++i) arr.ptr[at_ + i] = src.ptr[i];
    } else {
        std::memcpy(arr.ptr + at_, src.ptr, add * sizeof(T));
    }
    _set_size(arr, sz + add);
    return sz + add;
}

// Release capacity beyond the current length; an empty array gives its block back.
template <class T>
void shrink_to_fit(Array<T>& arr) {
    size_t sz = len(arr);
    size_t cap = capacity(arr);
    if (arr.ptr == nullptr || cap == sz) return;
    if (sz == 0) {
        _free_storage(arr);
        return;
    }
    arr.ptr = static_cast<T*>(std::realloc(static_cast<void*>(arr.ptr), sz * sizeof(T)));
    arr.capacity = sz;
}

template <class T>
Array<T> concat(const Array<T>& a, const Array<T>& b) {
    size_t len_a = len(a);
    size_t len_b = len(b);
    size_t total = len_a + len_b;
    // array.phorm's `Array<T> result;` is the zero-initialized empty array, not the
    // default constructor's minimum block; the (data, 0) constructor is that value here.
    Array<T> result(static_cast<const T*>(nullptr), 0);
    size_t min_cap = total;
    if (min_cap < ARRAY_MIN_CAP) min_cap = ARRAY_MIN_CAP;
    reserve(result, min_cap);
    // Both sides guard this, and the Phorm side does so BECAUSE of this port: the original
    // memcpy'd both halves unconditionally, which aliases an owning T's inner pointers so
    // the second destructor to run frees them again. That was first written down here as a
    // "divergence" and only fixed in scripts/modules/array.phorm once run_tu.phorm actually
    // reproduced the double-free. The lesson: a port finding the original doing something
    // unsafe has found a BUG, not a language difference.
    if (len_a > 0) {
        if constexpr (!std::is_trivially_copyable_v<T>) {
            for (size_t i = 0; i < len_a; ++i) result.ptr[i] = a.ptr[i];
        } else {
            std::memcpy(result.ptr, a.ptr, len_a * sizeof(T));
        }
    }
    if (len_b > 0) {
        if constexpr (!std::is_trivially_copyable_v<T>) {
            for (size_t i = 0; i < len_b; ++i) result.ptr[len_a + i] = b.ptr[i];
        } else {
            std::memcpy(result.ptr + len_a, b.ptr, len_b * sizeof(T));
        }
    }
    _set_size(result, total);
    return result;
}

// --- Element access --------------------------------------------------------

template <class T>
void _bounds_check(const Array<T>& arr, size_t index, const char* who) {
    size_t sz = len(arr);
    if (index >= sz) {
        // array.phorm composes this message rather than interpolating it: `string`
        // imports array, so the cycle makes interpolation unavailable there.
        std::fprintf(stderr, "%s: index out of bounds\n", who);
        std::abort();
    }
}

template <class T>
T* at(Array<T>& arr, size_t index) {
    _bounds_check(arr, index, "at");
    return arr.ptr + index;
}

template <class T>
const T* at(const Array<T>& arr, size_t index) {
    _bounds_check(arr, index, "at");
    return arr.ptr + index;
}

// Only a reader handing back a pointer INTO the container needs the const/mutable pair,
// because only there does the return type differ. Same rule as array.phorm.
template <class T>T*       front(Array<T>& arr)             { return arr.ptr; }
template <class T>const T* front(const Array<T>& arr)       { return arr.ptr; }
template <class T>T*       back(Array<T>& arr)              { return arr.ptr + (len(arr) - 1); }
template <class T>const T* back(const Array<T>& arr)        { return arr.ptr + (len(arr) - 1); }
template <class T>T*       begin(Array<T>& arr)             { return arr.ptr; }
template <class T>const T* begin(const Array<T>& arr)       { return arr.ptr; }
template <class T>T*       end(Array<T>& arr)               { return arr.ptr + len(arr); }
template <class T>const T* end(const Array<T>& arr)         { return arr.ptr + len(arr); }

template <class T>
size_t find(const Array<T>& arr, const T& val) {
    size_t sz = len(arr);
    for (size_t i = 0; i < sz; ++i) {
        if (arr.ptr[i] == val) return i;
    }
    return NPOS;
}

template <class T>
bool contains(const Array<T>& arr, const T& val) { return find(arr, val) != NPOS; }

template <class T>
bool operator==(const Array<T>& a, const Array<T>& b) {
    size_t n = len(a);
    if (n != len(b)) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!(a.ptr[i] == b.ptr[i])) return false;
    }
    return true;
}

template <class T>
bool operator!=(const Array<T>& a, const Array<T>& b) { return !(a == b); }

}  // namespace pstd

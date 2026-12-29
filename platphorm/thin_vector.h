#pragma once

#include <algorithm>    // std::equal, std::max, std::rotate
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>      // std::destroy, std::uninitialized_move
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

// A vector that is one pointer wide: its size and capacity sit in front of the elements, in the
// same allocation, and an empty one that never grew allocates nothing. For a list held by value
// in an object there are many of, usually empty or short, where std::vector's three words are
// most of the object. The interface is the part of std::vector's that its users call; iterators
// are pointers and are invalidated as std::vector's are.
template <class T>
struct ThinVector {
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using iterator = T*;
    using const_iterator = const T*;

    ThinVector() = default;
    ThinVector(ThinVector&& other) noexcept : elems_(std::exchange(other.elems_, nullptr)) {}
    ThinVector(const ThinVector& other) requires std::is_copy_constructible_v<T> {
        assign(other.begin(), other.end());
    }
    ThinVector(std::initializer_list<T> values) requires std::is_copy_constructible_v<T> {
        assign(values.begin(), values.end());
    }
    template <std::input_iterator It>
    ThinVector(It first, It last) { assign(first, last); }
    ThinVector(size_t n, const T& v) requires std::is_copy_constructible_v<T> {
        reserve(n);
        while (size() < n) emplace_back(v);
    }
    ThinVector& operator=(ThinVector&& other) noexcept {
        if (this != &other) {
            release();
            elems_ = std::exchange(other.elems_, nullptr);
        }
        return *this;
    }
    ThinVector& operator=(const ThinVector& other) requires std::is_copy_constructible_v<T> {
        if (this != &other) assign(other.begin(), other.end());
        return *this;
    }
    ~ThinVector() { release(); }

    size_t size() const { return elems_ ? head()->size : 0; }
    size_t capacity() const { return elems_ ? head()->capacity : 0; }
    bool empty() const { return size() == 0; }

    T* data() { return elems_; }
    const T* data() const { return elems_; }
    T* begin() { return elems_; }
    const T* begin() const { return elems_; }
    T* end() { return elems_ + size(); }
    const T* end() const { return elems_ + size(); }
    std::reverse_iterator<T*> rbegin() { return std::reverse_iterator<T*>(end()); }
    std::reverse_iterator<const T*> rbegin() const { return std::reverse_iterator<const T*>(end()); }
    std::reverse_iterator<T*> rend() { return std::reverse_iterator<T*>(begin()); }
    std::reverse_iterator<const T*> rend() const { return std::reverse_iterator<const T*>(begin()); }

    T& operator[](size_t i) { return elems_[i]; }
    const T& operator[](size_t i) const { return elems_[i]; }
    T& at(size_t i) {
        checkIndex(i);
        return elems_[i];
    }
    const T& at(size_t i) const {
        checkIndex(i);
        return elems_[i];
    }
    void checkIndex(size_t i) const {
        if (i >= size()) throw std::out_of_range("ThinVector::at: past the end");
    }
    T& front() { return elems_[0]; }
    const T& front() const { return elems_[0]; }
    T& back() { return elems_[head()->size - 1]; }
    const T& back() const { return elems_[head()->size - 1]; }

    void reserve(size_t n) {
        if (n > capacity()) moveTo(allocate(n));
    }

    template <class... Args>
    T& emplace_back(Args&&... args) {
        const size_t n = size();
        if (n == capacity()) {
            // The new element is built first: an argument may refer into this vector.
            T* const grown = allocate(std::max(n + 1, n + n / 2));
            new (grown + n) T(std::forward<Args>(args)...);
            moveTo(grown);
        } else {
            new (elems_ + n) T(std::forward<Args>(args)...);
        }
        head()->size = static_cast<uint32_t>(n + 1);
        return elems_[n];
    }
    void push_back(T&& v) { emplace_back(std::move(v)); }
    void push_back(const T& v) { emplace_back(v); }

    void pop_back() {
        std::destroy_at(&back());
        --head()->size;
    }

    void clear() {
        if (!elems_) return;
        std::destroy(begin(), end());
        head()->size = 0;
    }

    // Grown elements are value-initialized, as std::vector's are.
    void resize(size_t n) {
        if (n < size()) {
            std::destroy(begin() + n, end());
            head()->size = static_cast<uint32_t>(n);
            return;
        }
        reserve(n);
        while (size() < n) emplace_back();
    }

    template <std::input_iterator It>
    void assign(It first, It last) {
        clear();
        if constexpr (std::random_access_iterator<It>) reserve(static_cast<size_t>(last - first));
        for (; first != last; ++first) emplace_back(*first);
    }

    bool operator==(const ThinVector& other) const {
        return std::equal(begin(), end(), other.begin(), other.end());
    }

    // Each returns the position of the first element inserted, or the one after those erased.
    T* insert(const T* pos, T v) {
        const size_t at = static_cast<size_t>(pos - elems_);
        emplace_back(std::move(v));
        std::rotate(begin() + at, end() - 1, end());
        return begin() + at;
    }
    template <class It>
    T* insert(const T* pos, It first, It last) {
        const size_t at = static_cast<size_t>(pos - elems_);
        const size_t before = size();
        for (; first != last; ++first) emplace_back(*first);
        std::rotate(begin() + at, begin() + before, end());
        return begin() + at;
    }
    T* erase(const T* pos) { return erase(pos, pos + 1); }
    T* erase(const T* first, const T* last) {
        T* const to = begin() + (first - elems_);
        T* const kept = std::move(begin() + (last - elems_), end(), to);
        std::destroy(kept, end());
        if (elems_) head()->size = static_cast<uint32_t>(kept - elems_);
        return to;
    }

    // ---- the storage ------------------------------------------------------------------------
    struct Head {
        uint32_t size;
        uint32_t capacity;
    };
    static constexpr size_t kElemsAt = std::max(sizeof(Head), alignof(T));
    static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__, "operator new aligns to less than T needs");

    Head* head() { return reinterpret_cast<Head*>(reinterpret_cast<char*>(elems_) - kElemsAt); }
    const Head* head() const {
        return reinterpret_cast<const Head*>(reinterpret_cast<const char*>(elems_) - kElemsAt);
    }

    // Room for `n` elements, none of them built.
    static T* allocate(size_t n) {
        if (n > UINT32_MAX) throw std::length_error("ThinVector: more than 2^32 - 1 elements");
        char* const block = static_cast<char*>(::operator new(kElemsAt + n * sizeof(T)));
        new (block) Head{0, static_cast<uint32_t>(n)};
        return reinterpret_cast<T*>(block + kElemsAt);
    }
    // The elements move into `grown`, an allocation with room for them, which becomes the storage.
    void moveTo(T* grown) {
        const size_t n = size();
        std::uninitialized_move(begin(), end(), grown);
        release();
        elems_ = grown;
        head()->size = static_cast<uint32_t>(n);
    }
    void release() {
        if (!elems_) return;
        std::destroy(begin(), end());
        ::operator delete(head());
        elems_ = nullptr;
    }

    T* elems_ = nullptr;
};

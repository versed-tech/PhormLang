#pragma once

#include <cstddef>
#include <cstring>  // for memcpy
#include <memory>
#include <algorithm>
#include <type_traits>  // std::is_trivially_copyable
#include <utility>  // for std::swap

/**
 * SmallVector - Vector with inline storage for small sizes
 *
 * Stores first N elements inline to avoid heap allocation.
 * Falls back to heap for larger sizes. Optimized for stack frames
 * where most functions have small register/result counts.
 *
 * Uses unique_ptr for heap memory management.
 * Optimized for trivially copyable types (uses memcpy).
 */
template<typename T, size_t N>
class SmallVector {
    static_assert(std::is_trivially_copyable<T>::value,
                  "SmallVector only supports trivially copyable types");

    alignas(T) char inline_storage_[N * sizeof(T)];
    std::unique_ptr<T[]> heap_storage_;
    T* data_;
    size_t size_ = 0;
    size_t capacity_ = N;

    T* inlinePtr() { return reinterpret_cast<T*>(inline_storage_); }
    const T* inlinePtr() const { return reinterpret_cast<const T*>(inline_storage_); }
    bool isInline() const { return data_ == inlinePtr(); }

public:
    SmallVector() : data_(inlinePtr()) {}

    // Move constructor
    SmallVector(SmallVector&& other) noexcept : data_(inlinePtr()) {
        swap(other);
    }

    // Move assignment
    SmallVector& operator=(SmallVector&& other) noexcept {
        if (this != &other) {
            // Reset to inline state, then swap
            heap_storage_.reset();
            data_ = inlinePtr();
            size_ = 0;
            capacity_ = N;
            swap(other);
        }
        return *this;
    }

    // Copy constructor (for coroutine state snapshots)
    SmallVector(const SmallVector& other) : data_(inlinePtr()), size_(other.size_) {
        if (other.size_ > N) {
            // Need heap storage
            heap_storage_ = std::make_unique<T[]>(other.capacity_);
            data_ = heap_storage_.get();
            capacity_ = other.capacity_;
        }
        std::memcpy(data_, other.data_, size_ * sizeof(T));
    }

    // Copy assignment
    SmallVector& operator=(const SmallVector& other) {
        if (this != &other) {
            if (other.size_ > capacity_) {
                // Need to reallocate
                heap_storage_ = std::make_unique<T[]>(other.capacity_);
                data_ = heap_storage_.get();
                capacity_ = other.capacity_;
            }
            size_ = other.size_;
            std::memcpy(data_, other.data_, size_ * sizeof(T));
        }
        return *this;
    }

    void swap(SmallVector& other) noexcept {
        if (isInline() && other.isInline()) {
            // Both inline - swap element by element
            size_t maxSize = std::max(size_, other.size_);
            alignas(T) char temp[N * sizeof(T)];
            std::memcpy(temp, inline_storage_, maxSize * sizeof(T));
            std::memcpy(inline_storage_, other.inline_storage_, maxSize * sizeof(T));
            std::memcpy(other.inline_storage_, temp, maxSize * sizeof(T));
        } else if (isInline()) {
            // We're inline, other is on heap
            std::memcpy(other.inline_storage_, inline_storage_, size_ * sizeof(T));
            heap_storage_ = std::move(other.heap_storage_);
            data_ = heap_storage_.get();
            other.data_ = other.inlinePtr();
        } else if (other.isInline()) {
            // We're on heap, other is inline
            std::memcpy(inline_storage_, other.inline_storage_, other.size_ * sizeof(T));
            other.heap_storage_ = std::move(heap_storage_);
            other.data_ = other.heap_storage_.get();
            data_ = inlinePtr();
        } else {
            // Both on heap - just swap pointers
            std::swap(heap_storage_, other.heap_storage_);
            std::swap(data_, other.data_);
        }
        std::swap(size_, other.size_);
        std::swap(capacity_, other.capacity_);
    }

    void resize(size_t n, T val) {
        if (n > capacity_) {
            // Need to grow - allocate on heap
            size_t newCap = std::max(n, capacity_ * 2);
            auto newStorage = std::make_unique<T[]>(newCap);
            std::memcpy(newStorage.get(), data_, size_ * sizeof(T));
            // unique_ptr move assignment automatically frees old storage
            heap_storage_ = std::move(newStorage);
            data_ = heap_storage_.get();
            capacity_ = newCap;
        }
        // Initialize new elements
        for (size_t i = size_; i < n; ++i) {
            data_[i] = val;
        }
        size_ = n;
    }

    void clear() { size_ = 0; }  // Keep capacity

    void push_back(T v) { resize(size_ + 1, v); }
    void pop_back() noexcept { --size_; }

    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }

    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }

    T* data() { return data_; }
    const T* data() const { return data_; }

    T* begin() { return data_; }
    T* end() { return data_ + size_; }
    const T* begin() const { return data_; }
    const T* end() const { return data_ + size_; }

    T& back() { return data_[size_ - 1]; }
    const T& back() const { return data_[size_ - 1]; }
};

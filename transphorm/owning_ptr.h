#pragma once

#include <memory>
#include <utility>

// The sole owner of one heap `T`, never null. It passes its own constness on: through a const
// owner the `T` is const, as a member held by value would be. std::unique_ptr hands out a
// mutable `T` either way, so a payload moved behind one could be written through a const Node.
template <class T>
struct OwningPtr {
    explicit OwningPtr(std::unique_ptr<T> p) : ptr(std::move(p)) {}

    T& operator*() { return *ptr; }
    const T& operator*() const { return *ptr; }
    T* operator->() { return ptr.get(); }
    const T* operator->() const { return ptr.get(); }

    std::unique_ptr<T> ptr;
};
